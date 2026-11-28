#!/usr/bin/env bash
# Simulate two phones sending photos over Wi-Fi: copies the k-th photo of
# <set>/phone1 and <set>/phone2 into the incoming folders every <interval>
# seconds. Each file is written in two chunks with a pause, like a slow
# transfer, so the watcher's "wait until fully written" logic is exercised.
#
# Usage: bash scripts/simulate_phones.sh <set_dir> [interval_s=2] [incoming=data/incoming] [shared]
#   shared  -> write both phones into <incoming>/ itself (like LocalSend's single folder)
# Run uav_stitch --mode watch in another terminal first.
set -e
SET="${1:?usage: simulate_phones.sh <set_dir> [interval] [incoming] [shared]}"
INTERVAL="${2:-2}"
IN="${3:-data/incoming}"
SHARED="${4:-}"
D1="$IN/phone1"; D2="$IN/phone2"
[ -n "$SHARED" ] && D1="$IN" && D2="$IN"
mkdir -p "$D1" "$D2"

mapfile -t P1 < <(ls "$SET/phone1" 2>/dev/null | sort)
mapfile -t P2 < <(ls "$SET/phone2" 2>/dev/null | sort)
N=${#P1[@]}; [ ${#P2[@]} -gt $N ] && N=${#P2[@]}
echo "sending $N round(s) every ${INTERVAL}s: ${#P1[@]} photo(s) from phone1, ${#P2[@]} from phone2"

send() {   # send <src> <dst>: two chunks, 0.3 s apart
  local src="$1" dst="$2" size half
  size=$(stat -c %s "$src"); half=$((size / 2))
  head -c "$half" "$src" > "$dst"
  sleep 0.3
  tail -c +"$((half + 1))" "$src" >> "$dst"
}

for ((k = 0; k < N; k++)); do
  [ $k -lt ${#P1[@]} ] && { send "$SET/phone1/${P1[$k]}" "$D1/p1_${P1[$k]}" & }
  [ $k -lt ${#P2[@]} ] && { send "$SET/phone2/${P2[$k]}" "$D2/p2_${P2[$k]}" & }
  wait
  echo "round $((k + 1))/$N sent"
  [ $k -lt $((N - 1)) ] && sleep "$INTERVAL"
done
echo "done"
