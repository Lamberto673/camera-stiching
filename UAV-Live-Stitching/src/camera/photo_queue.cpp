#include "camera/photo_queue.h"

#include <utility>

namespace camera {

bool PhotoQueue::push(PhotoItem item) {
    std::lock_guard<std::mutex> lk(m_);
    bool keptAll = true;
    while (q_.size() >= capacity_) {
        q_.pop_front();
        ++dropped_;
        keptAll = false;
    }
    q_.push_back(std::move(item));
    return keptAll;
}

bool PhotoQueue::pop(PhotoItem& out) {
    std::lock_guard<std::mutex> lk(m_);
    if (q_.empty()) return false;
    out = std::move(q_.front());
    q_.pop_front();
    return true;
}

bool PhotoQueue::headKey(PhotoItem::Wall::time_point& key) const {
    std::lock_guard<std::mutex> lk(m_);
    if (q_.empty()) return false;
    key = q_.front().orderKey;
    return true;
}

std::size_t PhotoQueue::size() const {
    std::lock_guard<std::mutex> lk(m_);
    return q_.size();
}

std::uint64_t PhotoQueue::dropped() const {
    std::lock_guard<std::mutex> lk(m_);
    return dropped_;
}

} // namespace camera
