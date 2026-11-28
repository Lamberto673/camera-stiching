#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "camera/exif.h"
#include "camera/photo_source.h"
#include "camera/video_stream.h"
#include "config/config.h"
#include "evaluation/benchmark.h"
#include "evaluation/dashboard.h"
#include "evaluation/sysinfo.h"
#include "optimization/gemm.h"
#include "vision/stitch_pipeline.h"

using namespace camera;
using namespace vision;

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
double msBetween(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::atomic<bool> g_stop{false};
void onSignal(int) { g_stop = true; }

struct Options {
    std::string mode = "live";  // unchanged default; see --help
    std::string img1, img2, dir;
    std::string out;            // default depends on mode
    std::string csv;            // per-run / per-photo CSV
    std::string appendSummary;  // static: append one median row (SIFT sweep)
    std::string cam1 = "0", cam2 = "0";
    std::uint64_t frameLimit = 0;
    double maxSkewMs = 50.0;    // live: max capture-time difference of a frame pair
    int repeat = 1;
    int threads = 0;            // 0 -> physical cores
    int maxWidth = config::MAX_PHOTO_WIDTH;
    bool display = config::DEFAULT_DISPLAY;
    // watch / playback
    std::string in1 = "data/incoming/phone1", in2 = "data/incoming/phone2", inShared;
    std::string phone1Model, phone2Model;
    std::string set;
    double interval = 1.0 / config::PHOTOS_PER_SEC_PER_PHONE;   // 2 s
    double offset2 = 0.0;
    std::size_t queueCap = 8;
    double staleSec = 10.0;
    int pollMs = 200;
    bool includeExisting = false;
    bool orderByCapture = true;
    int maxPhotos = 0;
    double durationSec = 0.0;
    int attempts = 3;
    // results: watch/playback write everything into one session folder
    std::string sessionDir;     // default results/sessions/<date_time>_<mode>_<version>
    bool savePhotos = true;     // watch: copy received photos into the session (replayable set)
    bool outSet = false, csvSet = false;
    PipelineOptions pipe;
};

bool parseVersion(const std::string& s, gemm::Version& v) {
    if (s == "V0" || s == "v0" || s == "0") { v = gemm::Version::V0; return true; }
    if (s == "V1" || s == "v1" || s == "1") { v = gemm::Version::V1; return true; }
    if (s == "V2" || s == "v2" || s == "2") { v = gemm::Version::V2; return true; }
    if (s == "V3" || s == "v3" || s == "3") { v = gemm::Version::V3; return true; }
    return false;
}

const char* matcherName(MatcherMode m) {
    return m == MatcherMode::Gemm ? "gemm" : "baseline";
}

void printUsage(const char* argv0) {
    std::printf(
        "UAV Photo Stitching\n"
        "Usage: %s --mode <mode> [options]\n"
        "Modes:\n"
        "  static    two photos:  --img1 A --img2 B [--repeat N] [--csv f] [--append-summary f]\n"
        "  photos    one folder, file-name order -> mosaic:  --dir D [--csv f]\n"
        "  watch     LIVE: photos arriving from two phones (default folders\n"
        "            data/incoming/phone1, data/incoming/phone2):\n"
        "              --in1 D1 --in2 D2      one folder per phone, or\n"
        "              --in D                 one shared folder (e.g. LocalSend), phones\n"
        "                                     told apart by EXIF camera model\n"
        "              [--phone1-model S --phone2-model S]  substring of each phone's model\n"
        "              [--include-existing] [--poll-ms 200] [--stale 10]\n"
        "  playback  replay data/sets/<name>/phone{1,2}/ at a fixed interval:\n"
        "              --set <name or folder> [--interval 2.0] [--offset2 0]\n"
        "  live      legacy dual video: --cam1/--cam2 <index | file:path | http://url>\n"
        "            [--max-skew-ms 50] [--frames N]  (default mode)\n"
        "Pipeline:\n"
        "  --version V0|V1|V2|V3   GEMM version (default V0; keys 0-3 switch live)\n"
        "  --matcher gemm|baseline custom GEMM matcher or OpenCV BFMatcher (default gemm)\n"
        "  --threads N             OpenMP threads for V3 (default = physical cores)\n"
        "  --sift-features N       SIFT feature cap (default %d, 0 = unlimited)\n"
        "  --max-width PX          downscale photos before SIFT (default %d, 0 = off)\n"
        "  --attempts N            watch/playback: registration candidates per photo (default 3)\n"
        "Watch/playback:\n"
        "  --queue N               per-phone queue capacity, oldest dropped when full (default 8)\n"
        "  --order capture|arrival order photos across phones (default capture = EXIF time)\n"
        "  --max-photos N, --duration S   stop after N processed photos / S seconds\n"
        "  results go to results/sessions/<date_time>_<mode>_<version>/ (mosaic.jpg,\n"
        "  dashboard.jpg, photos.csv, summary.txt, phone1/ phone2/ = received photos;\n"
        "  replay later with --mode playback --set <that folder>)\n"
        "  --session-dir D        use folder D instead;  --no-save-photos  don't copy photos\n"
        "Other:\n"
        "  --out PATH  --csv PATH  --no-display  --help\n"
        "Keys (display): 0-3 version, b matcher, r reset mosaic, s save, q quit\n",
        argv0, config::SIFT_MAX_FEATURES, config::MAX_PHOTO_WIDTH);
}

void printHeader(const Options& o) {
    std::printf("cpu=%s cores=%d/%d avx2_fma=%s%s | version=%s matcher=%s threads=%d "
                "sift_features=%d max_width=%d\n",
                evaluation::cpu_model().c_str(), evaluation::physical_core_count(),
                evaluation::logical_core_count(), gemm::cpu_has_avx2_fma() ? "yes" : "no",
                gemm::avx2_disabled_by_env() ? " (disabled by UAV_DISABLE_AVX2)" : "",
                gemm::version_name(o.pipe.version), matcherName(o.pipe.matcher),
                gemm::max_threads(), o.pipe.sift_features, o.maxWidth);
    if (!gemm::cpu_supports_avx2() &&
        (o.pipe.version == gemm::Version::V2 || o.pipe.version == gemm::Version::V3)) {
        std::printf("WARNING: AVX2/FMA unavailable -> %s falls back to the V1 kernel; "
                    "its timings are not a valid V2/V3 measurement.\n",
                    gemm::version_name(o.pipe.version));
    }
}

void showScaled(const char* win, const cv::Mat& img) {
    cv::Mat view = img;
    if (view.cols > config::DISPLAY_WIDTH) {
        const double s = double(config::DISPLAY_WIDTH) / view.cols;
        cv::resize(view, view, cv::Size(), s, s, cv::INTER_AREA);
    }
    cv::imshow(win, view);
}

void ensureParentDir(const std::string& path) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }
}

double medianOf(const std::vector<double>& v) { return evaluation::median(v); }

// --------------------------------------------------------------------------
// static: one pair, optionally repeated for stable per-stage medians
// --------------------------------------------------------------------------
int runStatic(const Options& o) {
    if (o.img1.empty() || o.img2.empty()) {
        std::cerr << "--img1 and --img2 are required in static mode\n";
        return 1;
    }
    Photo pA, pB;
    if (!loadPhoto(o.img1, o.maxWidth, pA) || !loadPhoto(o.img2, o.maxWidth, pB)) {
        std::cerr << "Failed to load images: " << o.img1 << ", " << o.img2 << "\n";
        return 1;
    }
    std::printf("img1=%s %dx%d -> %dx%d | img2=%s %dx%d -> %dx%d\n",
                o.img1.c_str(), pA.original.width, pA.original.height, pA.image.cols, pA.image.rows,
                o.img2.c_str(), pB.original.width, pB.original.height, pB.image.cols, pB.image.rows);

    StitchPipeline pipe(o.pipe);
    const int repeat = std::max(1, o.repeat);
    if (repeat > 1) {           // one discarded warm-up run
        PairResult warm;
        pipe.stitchPair(pA.image, pB.image, warm);
    }

    std::vector<PairResult> runs;
    cv::Mat pano;
    for (int r = 0; r < repeat; ++r) {
        PairResult pr;
        pano = pipe.stitchPair(pA.image, pB.image, pr);
        runs.push_back(pr);
        if (!pr.ok) break;
    }
    const PairResult& last = runs.back();
    if (!last.ok) {
        std::cerr << "Stitching failed: " << last.align.reason
                  << " (featuresA=" << last.featuresA << " featuresB=" << last.featuresB
                  << " matches=" << last.align.matches << " inliers=" << last.align.inliers << ")\n";
        return 1;
    }

    auto med = [&](auto field) {
        std::vector<double> v;
        for (const auto& r : runs) v.push_back(field(r));
        return medianOf(v);
    };
    const double mGray = med([](const PairResult& r) { return r.gray_ms; });
    const double mSift = med([](const PairResult& r) { return r.sift_ms; });
    const double mTr   = med([](const PairResult& r) { return r.align.match.transpose_ms; });
    const double mGemm = med([](const PairResult& r) { return r.align.match.gemm_ms; });
    const double mEpi  = med([](const PairResult& r) { return r.align.match.epilogue_ms; });
    const double mNn   = med([](const PairResult& r) { return r.align.match.nn_ms; });
    const double mMat  = med([](const PairResult& r) { return r.align.match.total_ms; });
    const double mRan  = med([](const PairResult& r) { return r.align.ransac_ms; });
    const double mComp = med([](const PairResult& r) { return r.compose_ms; });
    const double mTot  = med([](const PairResult& r) { return r.total_ms; });

    ensureParentDir(o.out);
    cv::imwrite(o.out, pano);
    std::printf("featuresA=%d featuresB=%d matches=%d inliers=%d reprojErr=%.3fpx out=%s (%dx%d)\n",
                last.featuresA, last.featuresB, last.align.matches, last.align.inliers,
                last.align.reprojErr, o.out.c_str(), pano.cols, pano.rows);
    std::printf("median over %d run(s), ms (load not included: decode %.1f + %.1f, resize %.1f + %.1f):\n",
                repeat, pA.decode_ms, pB.decode_ms, pA.resize_ms, pB.resize_ms);
    std::printf("  gray %.2f | sift %.2f | match %.2f [transpose %.2f, gemm %.2f, epilogue %.2f, nn %.2f]"
                " | ransac %.2f | compose %.2f | total %.2f\n",
                mGray, mSift, mMat, mTr, mGemm, mEpi, mNn, mRan, mComp, mTot);
    if (o.pipe.matcher == MatcherMode::Baseline)
        std::printf("  (baseline = OpenCV BFMatcher: only the match total is measured)\n");
    else if (mGemm > 0)
        std::printf("  GEMM %dx%dx128: %.1f GFLOP/s\n", last.featuresA, last.featuresB,
                    2.0 * last.featuresA * last.featuresB * 128 / (mGemm * 1e6));

    if (!o.csv.empty()) {
        ensureParentDir(o.csv);
        std::ofstream f(o.csv);
        f << "run,version,matcher,threads,featuresA,featuresB,matches,inliers,reproj_err_px,"
             "gray_ms,sift_ms,alloc_ms,transpose_ms,gemm_ms,epilogue_ms,nn_ms,match_ms,ransac_ms,compose_ms,total_ms\n";
        for (std::size_t i = 0; i < runs.size(); ++i) {
            const auto& r = runs[i];
            f << i << ',' << gemm::version_name(o.pipe.version) << ',' << matcherName(o.pipe.matcher) << ','
              << gemm::max_threads() << ',' << r.featuresA << ',' << r.featuresB << ','
              << r.align.matches << ',' << r.align.inliers << ',' << r.align.reprojErr << ','
              << r.gray_ms << ',' << r.sift_ms << ',' << r.align.match.alloc_ms << ','
              << r.align.match.transpose_ms << ','
              << r.align.match.gemm_ms << ',' << r.align.match.epilogue_ms << ','
              << r.align.match.nn_ms << ',' << r.align.match.total_ms << ','
              << r.align.ransac_ms << ',' << r.compose_ms << ',' << r.total_ms << '\n';
        }
        std::printf("CSV written to %s\n", o.csv.c_str());
    }

    if (!o.appendSummary.empty()) {
        ensureParentDir(o.appendSummary);
        const bool fresh = !std::filesystem::exists(o.appendSummary);
        std::ofstream f(o.appendSummary, std::ios::app);
        if (fresh)
            f << "img1,img2,width,sift_cap,version,matcher,threads,reps,featuresA,featuresB,matches,"
                 "inliers,reproj_err_px,sift_ms,gemm_ms,match_ms,ransac_ms,compose_ms,total_ms\n";
        f << o.img1 << ',' << o.img2 << ',' << pA.image.cols << ',' << o.pipe.sift_features << ','
          << gemm::version_name(o.pipe.version) << ',' << matcherName(o.pipe.matcher) << ','
          << gemm::max_threads() << ',' << repeat << ',' << last.featuresA << ',' << last.featuresB << ','
          << last.align.matches << ',' << last.align.inliers << ',' << last.align.reprojErr << ','
          << mSift << ',' << mGemm << ',' << mMat << ',' << mRan << ',' << mComp << ',' << mTot << '\n';
    }

    if (o.display) {
        showScaled("panorama", pano);
        cv::waitKey(0);
    }
    return 0;
}

// --------------------------------------------------------------------------
// photos: every photo in a folder, in order, into one growing mosaic
// --------------------------------------------------------------------------
int runPhotos(const Options& o) {
    const auto files = listPhotos(o.dir);
    if (files.size() < 2) {
        std::cerr << "--mode photos needs a --dir with at least 2 images (found "
                  << files.size() << " in '" << o.dir << "')\n";
        return 1;
    }

    StitchPipeline pipe(o.pipe);
    MosaicBuilder builder(pipe, 16000, o.attempts);

    std::ofstream csv;
    if (!o.csv.empty()) {
        ensureParentDir(o.csv);
        csv.open(o.csv);
        csv << "idx,file,orig_w,orig_h,w,h,features,attempts,matched_with,matches,inliers,reproj_err_px,"
               "decode_ms,resize_ms,gray_ms,sift_ms,alloc_ms,transpose_ms,gemm_ms,epilogue_ms,nn_ms,"
               "match_ms,match_all_ms,ransac_ms,compose_ms,total_ms,mosaic_w,mosaic_h,status\n";
    }

    std::vector<double> totals, gemms, sifts;
    int added = 0, skipped = 0;

    for (std::size_t idx = 0; idx < files.size() && !g_stop; ++idx) {
        const auto t0 = Clock::now();
        const std::string& file = files[idx];
        Photo p;
        MosaicStep s;
        if (!loadPhoto(file, o.maxWidth, p)) s.status = "load_failed";
        else s = builder.add(p.image, 0);
        const AlignResult& ar = s.align;
        const double total = msSince(t0);

        s.accepted ? ++added : ++skipped;
        if (s.accepted) {
            totals.push_back(total);
            sifts.push_back(s.sift_ms);
            if (s.status == "added") gemms.push_back(ar.match.gemm_ms);
        }
        const cv::Mat& mos = builder.mosaic().image();

        std::printf("[%zu/%zu] %-28s %4dx%-4d feat=%5d match=%5d inl=%5d err=%.2fpx "
                    "sift=%.0fms gemm=%.1fms total=%.0fms mosaic=%dx%d %s\n",
                    idx + 1, files.size(),
                    std::filesystem::path(file).filename().string().c_str(),
                    p.image.cols, p.image.rows, s.features, ar.matches, ar.inliers, ar.reprojErr,
                    s.sift_ms, ar.match.gemm_ms, total, mos.cols, mos.rows, s.status.c_str());

        if (csv) {
            csv << idx << ',' << std::filesystem::path(file).filename().string() << ','
                << p.original.width << ',' << p.original.height << ','
                << p.image.cols << ',' << p.image.rows << ',' << s.features << ','
                << s.attempts << ',' << s.matchedWith << ','
                << ar.matches << ',' << ar.inliers << ',' << ar.reprojErr << ','
                << p.decode_ms << ',' << p.resize_ms << ',' << s.gray_ms << ',' << s.sift_ms << ','
                << ar.match.alloc_ms << ',' << ar.match.transpose_ms << ',' << ar.match.gemm_ms << ','
                << ar.match.epilogue_ms << ',' << ar.match.nn_ms << ','
                << ar.match.total_ms << ',' << s.match_all_ms << ',' << ar.ransac_ms << ','
                << s.compose_ms << ',' << total << ',' << mos.cols << ',' << mos.rows << ','
                << s.status << '\n';
        }

        if (o.display && !mos.empty()) {
            showScaled("mosaic", mos);
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27) break;
        }
    }

    const Mosaic& mosaic = builder.mosaic();
    if (mosaic.empty()) {
        std::cerr << "No photo could be added to the mosaic\n";
        return 1;
    }
    ensureParentDir(o.out);
    cv::imwrite(o.out, mosaic.image());

    const double medTotal = medianOf(totals);
    std::printf("\nphotos: %d added, %d skipped | mosaic %dx%d -> %s\n",
                added, skipped, mosaic.image().cols, mosaic.image().rows, o.out.c_str());
    std::printf("median per photo: total %.1f ms (sift %.1f ms, gemm %.2f ms)\n",
                medTotal, medianOf(sifts), medianOf(gemms));
    std::printf("real-time (per-photo model, n=%d, f=%.2f/s): Tmax = %.0f ms -> %s",
                config::NUM_PHONES, config::PHOTOS_PER_SEC_PER_PHONE, config::TARGET_PHOTO_MS,
                medTotal <= config::TARGET_PHOTO_MS ? "MET" : "NOT MET");
    if (medTotal > config::TARGET_PHOTO_MS && medTotal > 0) {
        std::printf(" (backlog grows by %.2f photos/s)", config::ARRIVAL_RATE - 1000.0 / medTotal);
    }
    std::printf("\n");
    if (csv) std::printf("CSV written to %s\n", o.csv.c_str());

    if (o.display) {
        showScaled("mosaic", mosaic.image());
        cv::waitKey(0);
    }
    return 0;
}

// --------------------------------------------------------------------------
// watch / playback: photos arriving from two phones -> live mosaic
// --------------------------------------------------------------------------
int runSource(Options o) {
    PhotoSourceConfig cfg;
    cfg.maxWidth = o.maxWidth;
    cfg.pollMs = o.pollMs;
    cfg.queueCapacity = o.queueCap;
    cfg.staleSec = o.staleSec;
    cfg.includeExisting = o.includeExisting;
    cfg.orderByCapture = o.orderByCapture;
    double lambdaCfg = 0.0;     // configured arrival rate (photos/s), 0 = unknown

    if (o.mode == "watch") {
        cfg.mode = PhotoSourceConfig::Mode::Watch;
        if (!o.inShared.empty()) {
            cfg.sharedDir = o.inShared;
            cfg.routeModel[0] = o.phone1Model;
            cfg.routeModel[1] = o.phone2Model;
        } else {
            cfg.dir[0] = o.in1;
            cfg.dir[1] = o.in2;
        }
        lambdaCfg = config::ARRIVAL_RATE;
    } else {
        cfg.mode = PhotoSourceConfig::Mode::Playback;
        if (o.set.empty()) {
            std::cerr << "--set is required in playback mode\n";
            return 1;
        }
        namespace fs = std::filesystem;
        fs::path root = o.set;
        if (!fs::is_directory(root)) root = fs::path("data/sets") / o.set;
        if (fs::is_directory(root / "phone1") || fs::is_directory(root / "phone2")) {
            if (fs::is_directory(root / "phone1")) cfg.dir[0] = (root / "phone1").string();
            if (fs::is_directory(root / "phone2")) cfg.dir[1] = (root / "phone2").string();
        } else {
            cfg.dir[0] = root.string();     // flat set = one phone
        }
        cfg.intervalSec = o.interval;
        cfg.offsetSec[1] = o.offset2;
        const int nPhones = int(!cfg.dir[0].empty()) + int(!cfg.dir[1].empty());
        lambdaCfg = o.interval > 0 ? nPhones / o.interval : 0.0;
        std::printf("playback: %s | phone1=%s phone2=%s | interval %.2fs offset2 %.2fs\n",
                    root.string().c_str(), cfg.dir[0].empty() ? "-" : cfg.dir[0].c_str(),
                    cfg.dir[1].empty() ? "-" : cfg.dir[1].c_str(), o.interval, o.offset2);
    }

    // ---- session folder for all results of this run ----
    namespace fs = std::filesystem;
    std::string session = o.sessionDir;
    if (session.empty() && !(o.outSet && o.csvSet)) {
        const std::time_t now = std::time(nullptr);
        char ts[32];
        std::strftime(ts, sizeof(ts), "%Y-%m-%d_%H-%M-%S", std::localtime(&now));
        session = "results/sessions/" + std::string(ts) + "_" + o.mode + "_" +
                  gemm::version_name(o.pipe.version);
    }
    if (!session.empty()) {
        std::error_code ec;
        fs::create_directories(session, ec);
        if (!o.outSet) o.out = (fs::path(session) / "mosaic.jpg").string();
        if (!o.csvSet) o.csv = (fs::path(session) / "photos.csv").string();
        std::printf("results -> %s/\n", session.c_str());
    }
    const bool copyPhotos = !session.empty() && o.savePhotos && o.mode == "watch";

    PhotoSource src(cfg);
    std::string err;
    if (!src.start(err)) {
        std::cerr << "Cannot start photo source: " << err << "\n";
        return 1;
    }
    if (o.mode == "watch") {
        if (!cfg.sharedDir.empty())
            std::printf("watching shared folder %s (phones told apart by EXIF model)\n",
                        cfg.sharedDir.c_str());
        else
            std::printf("watching phone1=%s phone2=%s\n", cfg.dir[0].c_str(), cfg.dir[1].c_str());
        std::printf("drop photos into the folder(s); Ctrl+C or q to stop\n");
    }

    StitchPipeline pipe(o.pipe);
    MosaicBuilder builder(pipe, 16000, o.attempts);

    std::ofstream csv;
    ensureParentDir(o.csv);
    csv.open(o.csv);
    csv << "idx,phone,file,camera,captured_local,arrived_local,orig_w,orig_h,w,h,features,attempts,"
           "matched_with,matches,inliers,reproj_err_px,decode_ms,resize_ms,acquire_ms,queue_ms,"
           "sift_ms,match_ms,gemm_ms,ransac_ms,compose_ms,process_ms,e2e_ms,capture_to_mosaic_ms,"
           "backlog_after,version,matcher,status\n";

    const auto tStart = Clock::now();
    std::vector<double> procAll, e2eAll, queueAll, acqAll, capAll;
    std::deque<std::pair<Clock::time_point, double>> recent;   // (end time, process ms)
    MosaicStep lastStep;
    int processed = 0, accepted = 0, skipped = 0;
    cv::Mat lastView;
    bool dirty = true;

    auto dashboard = [&]() {
        evaluation::DashboardInfo info;
        info.phones[0] = src.status(0);
        info.phones[1] = src.status(1);
        char b[200];
        std::snprintf(b, sizeof(b), "%s %s  %d thr  [%s]", gemm::version_name(pipe.options().version),
                      matcherName(pipe.options().matcher), gemm::max_threads(), o.mode.c_str());
        info.headline = b;
        // Throughput over the last 30 s of processed photos.
        const auto now = Clock::now();
        while (!recent.empty() && now - recent.front().first > std::chrono::seconds(30)) recent.pop_front();
        double thr = 0.0;
        if (recent.size() >= 2)
            thr = (recent.size() - 1) /
                  std::max(1e-3, std::chrono::duration<double>(recent.back().first - recent.front().first).count());
        const double el = std::chrono::duration<double>(now - tStart).count();
        const auto r0 = info.phones[0].received, r1 = info.phones[1].received;
        std::snprintf(b, sizeof(b), "processed %d (ok %d, skipped %d)  backlog %zu  arrivals %.2f/s  done %.2f/s",
                      processed, accepted, skipped, src.backlog(), el > 0 ? (r0 + r1) / el : 0.0, thr);
        info.lines.push_back(b);
        std::snprintf(b, sizeof(b), "last: process %.0f ms (sift %.0f, match %.0f, gemm %.1f)  e2e %.0f ms",
                      procAll.empty() ? 0.0 : procAll.back(), lastStep.sift_ms, lastStep.match_all_ms,
                      lastStep.align.match.gemm_ms, e2eAll.empty() ? 0.0 : e2eAll.back());
        info.lines.push_back(b);
        std::snprintf(b, sizeof(b), "median: process %.0f ms  queue %.0f ms  e2e %.0f ms   Tmax %.0f ms",
                      medianOf(procAll), medianOf(queueAll), medianOf(e2eAll),
                      lambdaCfg > 0 ? 1000.0 / lambdaCfg : 0.0);
        info.lines.push_back(b);
        std::snprintf(b, sizeof(b), "features %d  matches %d  inliers %d  err %.2f px  tries %d  -> %s",
                      lastStep.features, lastStep.align.matches, lastStep.align.inliers,
                      lastStep.align.reprojErr, lastStep.attempts, lastStep.status.c_str());
        info.lines.push_back(b);
        const cv::Mat& m = builder.mosaic().image();
        std::snprintf(b, sizeof(b), "mosaic %dx%d, %d photos", m.cols, m.rows, builder.accepted());
        info.lines.push_back(b);
        info.help = "keys: 0-3 version  b matcher  r reset  s save  q quit";
        return evaluation::renderDashboard(builder.mosaic().image(), info);
    };

    auto lastDraw = Clock::now() - std::chrono::seconds(10);
    while (!g_stop) {
        PhotoItem item;
        if (!src.popNext(item)) {
            if (src.finished()) break;
            if (o.durationSec > 0 && msSince(tStart) > o.durationSec * 1000.0) break;
            if (o.display) {
                if (dirty || msSince(lastDraw) > 500) {     // refresh status (ages, stale) twice a second
                    lastView = dashboard();
                    cv::imshow("UAV GCS", lastView);
                    lastDraw = Clock::now();
                    dirty = false;
                }
                const int key = cv::waitKey(30);
                if (key == 'q' || key == 27) break;
                gemm::Version v;
                if (key >= '0' && key <= '3' && parseVersion(std::string(1, char(key)), v)) {
                    pipe.setVersion(v);
                    std::printf("[key] version -> %s\n", gemm::version_name(v));
                    dirty = true;
                } else if (key == 'b') {
                    pipe.setMatcher(pipe.options().matcher == MatcherMode::Gemm ? MatcherMode::Baseline
                                                                                 : MatcherMode::Gemm);
                    std::printf("[key] matcher -> %s\n", matcherName(pipe.options().matcher));
                    dirty = true;
                } else if (key == 'r') {
                    builder.reset();
                    std::printf("[key] mosaic reset\n");
                    dirty = true;
                } else if (key == 's' && !builder.mosaic().empty()) {
                    ensureParentDir(o.out);
                    cv::imwrite(o.out, builder.mosaic().image());
                    std::printf("[key] saved %s\n", o.out.c_str());
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            continue;
        }

        // ---- process one photo (timed) ----
        const auto tBegin = Clock::now();
        MosaicStep s = builder.add(item.image, item.phone);
        const auto tEnd = Clock::now();
        const auto wallEnd = std::chrono::system_clock::now();

        ++processed;
        s.accepted ? ++accepted : ++skipped;
        const double acquire = msBetween(item.detected, item.ready);   // finish writing + decode
        const double queue = msBetween(item.ready, tBegin);            // waiting for the pipeline
        const double process = msBetween(tBegin, tEnd);                // SIFT .. compose
        const double e2e = msBetween(item.detected, tEnd);             // arrival -> mosaic updated
        double capLat = -1.0;
        if (item.hasCapture)
            capLat = std::chrono::duration<double, std::milli>(wallEnd - item.captured).count();
        procAll.push_back(process);
        e2eAll.push_back(e2e);
        queueAll.push_back(queue);
        acqAll.push_back(acquire);
        if (capLat >= 0) capAll.push_back(capLat);
        recent.emplace_back(tEnd, process);
        lastStep = s;
        const std::size_t backlog = src.backlog();

        const std::string name = std::filesystem::path(item.path).filename().string();
        std::printf("[%s #%llu] %-24s feat=%5d tries=%d inl=%5d process=%6.0fms (sift %.0f, match %.0f, gemm %.1f) "
                    "queue=%5.0fms e2e=%6.0fms%s backlog=%zu %s\n",
                    item.phone == 0 ? "phone1" : "phone2", (unsigned long long)item.seq, name.c_str(),
                    s.features, s.attempts, s.align.inliers, process, s.sift_ms, s.match_all_ms,
                    s.align.match.gemm_ms, queue, e2e,
                    capLat >= 0 ? (" capture->mosaic=" + std::to_string(int(capLat)) + "ms").c_str() : "",
                    backlog, s.status.c_str());

        csv << processed - 1 << ',' << item.phone + 1 << ',' << name << ',' << '"' << item.camera << '"' << ','
            << (item.hasCapture ? formatLocalTime(item.captured) : std::string()) << ','
            << formatLocalTime(item.detectedWall) << ','
            << item.original.width << ',' << item.original.height << ','
            << item.image.cols << ',' << item.image.rows << ',' << s.features << ',' << s.attempts << ','
            << s.matchedWith << ',' << s.align.matches << ',' << s.align.inliers << ','
            << s.align.reprojErr << ',' << item.decode_ms << ',' << item.resize_ms << ','
            << acquire << ',' << queue << ',' << s.sift_ms << ',' << s.match_all_ms << ','
            << s.align.match.gemm_ms << ',' << s.ransac_all_ms << ',' << s.compose_ms << ','
            << process << ',' << e2e << ',' << capLat << ',' << backlog << ','
            << gemm::version_name(pipe.options().version) << ',' << matcherName(pipe.options().matcher)
            << ',' << s.status << '\n';
        csv.flush();

        if (copyPhotos) {   // keep the original file: the session becomes a playback set
            const fs::path dst = fs::path(session) / (item.phone == 0 ? "phone1" : "phone2");
            std::error_code ec;
            fs::create_directories(dst, ec);
            fs::copy_file(item.path, dst / name, fs::copy_options::overwrite_existing, ec);
        }

        if (s.accepted) {
            // Save after every update (outside the timed stages), so nothing is
            // lost if the run is killed (e.g. Ctrl+C through Git Bash -> WSL).
            ensureParentDir(o.out);
            cv::imwrite(o.out, builder.mosaic().image());
            const std::string dash =
                (std::filesystem::path(o.out).parent_path() / "dashboard.jpg").string();
            cv::imwrite(dash, dashboard());
            dirty = true;
        }
        if (o.display) {
            lastView = dashboard();
            cv::imshow("UAV GCS", lastView);
            lastDraw = Clock::now();
            dirty = false;
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27) break;
        }
        if (o.maxPhotos > 0 && processed >= o.maxPhotos) break;
    }
    src.stop();

    if (!builder.mosaic().empty()) {
        ensureParentDir(o.out);
        cv::imwrite(o.out, builder.mosaic().image());
        cv::imwrite((std::filesystem::path(o.out).parent_path() / "dashboard.jpg").string(), dashboard());
    }

    // ---- summary (printed and saved as summary.txt next to the mosaic) ----
    std::string sum;
    auto add = [&sum](const char* fmt, auto... args) {
        char b[512];
        std::snprintf(b, sizeof(b), fmt, args...);
        sum += b;
    };
    const double el = std::chrono::duration<double>(Clock::now() - tStart).count();
    add("=== summary (%s, %.1f s) ===\n", o.mode.c_str(), el);
    add("%s, version %s, matcher %s, %d threads, sift_features %d, max_width %d\n",
        evaluation::cpu_model().c_str(), gemm::version_name(pipe.options().version),
        matcherName(pipe.options().matcher), gemm::max_threads(), o.pipe.sift_features, o.maxWidth);
    for (int i = 0; i < 2; ++i) {
        const PhoneStatus p = src.status(i);
        const std::string cam = p.camera.empty() ? "" : "(" + p.camera + ")";
        add("phone%d %-24s received %llu  queued-for-processing %llu  corrupt %llu  duplicate %llu  "
            "dropped(queue full) %llu  %s\n",
            i + 1, cam.c_str(), (unsigned long long)p.received, (unsigned long long)p.decoded,
            (unsigned long long)p.corrupt, (unsigned long long)p.duplicate,
            (unsigned long long)p.droppedQueueFull,
            !p.everReceived ? "never sent" : (p.stale ? "STALE" : "OK"));
    }
    add("processed %d: %d added to mosaic, %d skipped (no alignment)\n", processed, accepted, skipped);
    add("median ms: acquire %.0f | queue %.0f | process %.0f | e2e arrival->mosaic %.0f",
        medianOf(acqAll), medianOf(queueAll), medianOf(procAll), medianOf(e2eAll));
    if (!capAll.empty()) add(" | capture->mosaic %.0f", medianOf(capAll));
    sum += "\n";
    if (lambdaCfg > 0 && !procAll.empty()) {
        const double tmax = 1000.0 / lambdaCfg, tp = medianOf(procAll);
        add("real-time, per-photo model: lambda = %.2f photos/s -> Tmax = %.0f ms; median process "
            "%.0f ms -> %s", lambdaCfg, tmax, tp, tp <= tmax ? "MET" : "NOT MET");
        if (tp > tmax) add(" (backlog grows by %.2f photos/s)", lambdaCfg - 1000.0 / tp);
        sum += "\n";
    }
    add("CSV: %s  mosaic: %s\n", o.csv.c_str(), o.out.c_str());
    std::printf("\n%s", sum.c_str());
    const std::string sumPath = (fs::path(o.out).parent_path() / "summary.txt").string();
    std::ofstream(sumPath) << sum;
    if (!session.empty()) {
        std::printf("all results in %s/  (mosaic.jpg, dashboard.jpg, photos.csv, summary.txt%s)\n",
                    session.c_str(), copyPhotos ? ", phone1/, phone2/" : "");
        if (copyPhotos && processed > 0)
            std::printf("replay this session: --mode playback --set %s\n", session.c_str());
    }
    return builder.mosaic().empty() ? 1 : 0;
}

// --------------------------------------------------------------------------
// live: legacy dual video streams, paired by capture timestamp
// --------------------------------------------------------------------------
std::string statusText(const PairResult& st, double fps, double proc_ms, double e2e_ms,
                       gemm::Version v, MatcherMode mode) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "fps=%.1f proc=%.0fms e2e=%.0fms %s/%s feat=%d/%d match=%d inl=%d err=%.2f",
                  fps, proc_ms, e2e_ms, matcherName(mode), gemm::version_name(v),
                  st.featuresA, st.featuresB, st.align.matches, st.align.inliers, st.align.reprojErr);
    return std::string(buf);
}

void drawStatus(cv::Mat& img, const std::string& text) {
    cv::rectangle(img, cv::Point(6, 2),
                  cv::Point(8 + static_cast<int>(text.size()) * 9 + 8, 28),
                  cv::Scalar(0, 0, 0), -1);
    cv::putText(img, text, cv::Point(12, 22), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
}

int runLive(const Options& o) {
    if (VideoSource::parse(o.cam1).type == VideoSource::Type::None ||
        VideoSource::parse(o.cam2).type == VideoSource::Type::None) {
        std::cerr << "Invalid camera source spec\n";
        return 1;
    }
    VideoStream s1("cam1", VideoSource::parse(o.cam1));
    VideoStream s2("cam2", VideoSource::parse(o.cam2));
    if (!s1.start() || !s2.start()) {
        std::cerr << "Failed to start video sources (cam1=" << o.cam1
                  << " cam2=" << o.cam2 << ")\n";
        return 1;
    }
    std::printf("Live mode: cam1=%s cam2=%s, pairs must be within %.0f ms (press q to quit)\n",
                s1.name().c_str(), s2.name().c_str(), o.maxSkewMs);

    StitchPipeline pipe(o.pipe);
    std::uint64_t panos = 0, windowPanos = 0, prevRx1 = 0, prevRx2 = 0, skewWaits = 0;
    PairResult lastStats;
    auto windowStart = Clock::now();
    double fps = 0.0, emaProc = 0.0, emaE2e = 0.0;
    bool haveEma = false;
    std::vector<double> skews;

    while (!g_stop) {
        // Pair by capture time: only stitch two frames taken within maxSkewMs
        // of each other; otherwise wait for the lagging camera's next frame.
        FrameBuffer::TimePoint t1, t2;
        const bool n1 = s1.peek_new(&t1);
        const bool n2 = s2.peek_new(&t2);
        bool didWork = false;
        if (n1 && n2) {
            const double skew = std::fabs(msBetween(t1, t2));
            if (skew <= o.maxSkewMs) {
                cv::Mat f1, f2;
                FrameBuffer::TimePoint c1, c2;
                if (s1.grab_latest(f1, &c1) && s2.grab_latest(f2, &c2)) {
                    skews.push_back(std::fabs(msBetween(c1, c2)));
                    const auto tBegin = Clock::now();
                    PairResult st;
                    cv::Mat pano = pipe.stitchPair(f1, f2, st);
                    const double proc = msSince(tBegin);
                    const double e2e = msBetween(std::min(c1, c2), Clock::now());
                    didWork = true;
                    if (!pano.empty()) {
                        ++panos;
                        ++windowPanos;
                        lastStats = st;
                        emaProc = haveEma ? 0.9 * emaProc + 0.1 * proc : proc;
                        emaE2e = haveEma ? 0.9 * emaE2e + 0.1 * e2e : e2e;
                        haveEma = true;
                        if (o.display) {
                            cv::Mat view = pano;
                            if (view.cols > config::DISPLAY_WIDTH) {
                                const double scale = double(config::DISPLAY_WIDTH) / view.cols;
                                cv::resize(view, view, cv::Size(), scale, scale);
                            }
                            drawStatus(view, statusText(st, fps, emaProc, emaE2e,
                                                        pipe.options().version, pipe.options().matcher));
                            cv::imshow("panorama", view);
                        }
                    }
                }
            } else {
                ++skewWaits;
            }
        }
        if (o.display) {
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27) break;
            gemm::Version v;
            if (key >= '0' && key <= '3' && parseVersion(std::string(1, char(key)), v)) pipe.setVersion(v);
        } else if (!didWork) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        const auto now = Clock::now();
        if (now - windowStart >= std::chrono::seconds(1)) {
            const double elapsed = std::chrono::duration<double>(now - windowStart).count();
            fps = windowPanos / elapsed;
            const std::uint64_t rx1 = s1.frames_received(), rx2 = s2.frames_received();
            const auto rate = [](std::uint64_t sup, std::uint64_t rx) { return rx ? 100.0 * sup / rx : 0.0; };
            std::printf("[live] out %.1f pano/s | in %.0f/%.0f fps | proc %.0f ms e2e %.0f ms | "
                        "pair skew median %.1f ms (waits %llu) | superseded %.0f%%/%.0f%% | err %.2fpx\n",
                        fps, double(rx1 - prevRx1) / elapsed, double(rx2 - prevRx2) / elapsed,
                        emaProc, emaE2e, medianOf(skews), (unsigned long long)skewWaits,
                        rate(s1.frames_superseded(), rx1), rate(s2.frames_superseded(), rx2),
                        lastStats.align.reprojErr);
            prevRx1 = rx1;
            prevRx2 = rx2;
            windowPanos = 0;
            windowStart = now;
        }
        if (o.frameLimit > 0 && panos >= o.frameLimit) break;
    }
    s1.stop();
    s2.stop();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return std::string(argv[++i]);
            };
            if (a == "--mode") o.mode = next();
            else if (a == "--img1") o.img1 = next();
            else if (a == "--img2") o.img2 = next();
            else if (a == "--dir") o.dir = next();
            else if (a == "--out") { o.out = next(); o.outSet = true; }
            else if (a == "--csv") { o.csv = next(); o.csvSet = true; }
            else if (a == "--session-dir") o.sessionDir = next();
            else if (a == "--no-save-photos") o.savePhotos = false;
            else if (a == "--append-summary") o.appendSummary = next();
            else if (a == "--cam1") o.cam1 = next();
            else if (a == "--cam2") o.cam2 = next();
            else if (a == "--max-skew-ms") o.maxSkewMs = std::stod(next());
            else if (a == "--version") {
                const std::string v = next();
                if (!parseVersion(v, o.pipe.version)) throw std::runtime_error("unknown --version " + v);
            }
            else if (a == "--matcher") {
                const std::string m = next();
                if (m == "baseline") o.pipe.matcher = MatcherMode::Baseline;
                else if (m == "gemm") o.pipe.matcher = MatcherMode::Gemm;
                else throw std::runtime_error("unknown --matcher " + m);
            }
            else if (a == "--threads") o.threads = std::stoi(next());
            else if (a == "--sift-features") o.pipe.sift_features = std::stoi(next());
            else if (a == "--max-width") o.maxWidth = std::stoi(next());
            else if (a == "--repeat") o.repeat = std::stoi(next());
            else if (a == "--frames") o.frameLimit = std::stoull(next());
            else if (a == "--in1") o.in1 = next();
            else if (a == "--in2") o.in2 = next();
            else if (a == "--in") o.inShared = next();
            else if (a == "--phone1-model") o.phone1Model = next();
            else if (a == "--phone2-model") o.phone2Model = next();
            else if (a == "--set") o.set = next();
            else if (a == "--interval") o.interval = std::stod(next());
            else if (a == "--offset2") o.offset2 = std::stod(next());
            else if (a == "--queue") o.queueCap = std::stoul(next());
            else if (a == "--stale") o.staleSec = std::stod(next());
            else if (a == "--poll-ms") o.pollMs = std::stoi(next());
            else if (a == "--include-existing") o.includeExisting = true;
            else if (a == "--order") {
                const std::string v = next();
                if (v == "capture") o.orderByCapture = true;
                else if (v == "arrival") o.orderByCapture = false;
                else throw std::runtime_error("--order must be capture or arrival");
            }
            else if (a == "--max-photos") o.maxPhotos = std::stoi(next());
            else if (a == "--duration") o.durationSec = std::stod(next());
            else if (a == "--attempts") o.attempts = std::stoi(next());
            else if (a == "--no-display") o.display = false;
            else if (a == "--help" || a == "-h") { printUsage(argv[0]); return 0; }
            else throw std::runtime_error("unknown argument " + a);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        printUsage(argv[0]);
        return 1;
    }

    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    // Default V3 thread count = physical cores (no SMT oversubscription).
    gemm::set_num_threads(o.threads > 0 ? o.threads : evaluation::physical_core_count());

    if (o.out.empty()) {
        if (o.mode == "photos" || o.mode == "watch" || o.mode == "playback") o.out = "results/mosaic.jpg";
        else o.out = "results/pano.jpg";
    }
    printHeader(o);

    if (o.mode == "static") return runStatic(o);
    if (o.mode == "photos") {
        if (o.dir.empty()) {
            std::cerr << "--dir is required in photos mode\n";
            return 1;
        }
        return runPhotos(o);
    }
    if (o.mode == "watch" || o.mode == "playback") return runSource(o);
    if (o.mode == "live") return runLive(o);

    std::cerr << "Unknown mode: " << o.mode << " (static, photos, watch, playback, live)\n";
    return 1;
}
