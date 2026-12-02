#!/bin/bash
# gpu_stat_sampler.sh —— 基于 `x gpu stat` 的 GPU 利用率持续采样
#
# 数据来源：优先 x-cmd 的 `x gpu stat`；未安装 x-cmd 时自动退回直接读 ioreg
# （macOS 底层均为 ioreg -r -c AGXAccelerator 的 IOKit PerformanceStatistics：
#  Device/Renderer/Tiler Utilization % + In use system memory）
#
# 用法:
#   ./tools/gpu_stat_sampler.sh [-i 间隔秒] [-d 总时长秒|0=不限] [-o 输出.tsv] [-q]
#
# 示例:
#   ./tools/gpu_stat_sampler.sh -i 1 -d 600 -o results/<run_id>/gpu_stat.tsv
#   ./tools/gpu_stat_sampler.sh -i 2              # 不落盘，仅终端实时看
#   ./tools/gpu_stat_sampler.sh -i 1 -d 300 -q -o gpu_stat.tsv   # -q 终端静默，只写文件
#
# 输出格式（TSV，便于 pandas 直接 read_csv(sep='\t')）:
#   timestamp  epoch_s  gpu_util_pct  renderer_util_pct  tiler_util_pct  mem_in_use_mb
#
# 注意: 不覆盖已存在的输出文件，防止误写旧结果；Ctrl-C 随时安全退出。

set -euo pipefail

INTERVAL=1
DURATION=0     # 0 = 一直采，直到 Ctrl-C
OUT=""
QUIET=0

usage() { grep '^#' "$0" | grep -v '!/bin/bash' | sed 's/^# \{0,1\}//'; exit 0; }

while getopts "i:d:o:qh" opt; do
  case "$opt" in
    i) INTERVAL="$OPTARG" ;;
    d) DURATION="$OPTARG" ;;
    o) OUT="$OPTARG" ;;
    q) QUIET=1 ;;
    h) usage ;;
    *) usage ;;
  esac
done

# 数据源：优先 `x gpu stat`（需 x-cmd）；未安装 x-cmd 时直接读 ioreg，语义相同
if command -v x >/dev/null 2>&1; then
  gpu_src="x"
else
  gpu_src="ioreg"
  echo "提示: 未找到 x 命令，改用 ioreg 直接采样（与 x gpu stat 同源）" >&2
fi

if [ -n "$OUT" ]; then
  mkdir -p "$(dirname "$OUT")"
  if [ -e "$OUT" ]; then
    echo "错误: 输出文件已存在，拒绝覆盖: $OUT" >&2
    exit 1
  fi
  : > "$OUT"   # 此时文件尚不存在，安全创建
fi

finish() {
  [ "$QUIET" -eq 0 ] && { echo ""; echo "采样结束: 共 $COUNT 条"; }
  [ -n "$OUT" ] && echo "已写入: $OUT"
  exit 0
}
trap finish INT TERM

# 每行：终端可见（-q 静默）+ 可选落盘
emit() {
  [ "$QUIET" -eq 0 ] && echo "$1"
  [ -n "$OUT" ] && printf '%s\n' "$1" >> "$OUT"
}

emit "timestamp	epoch_s	gpu_util_pct	renderer_util_pct	tiler_util_pct	mem_in_use_mb"

START=$(date +%s)
COUNT=0

# 采集一次，输出四个字段：gpu ren til mem（缺值记空）
sample_once() {
  local raw gpu ren til mem
  if [ "$gpu_src" = "x" ]; then
    raw="$(x gpu stat 2>/dev/null || true)"
    gpu=$(printf '%s\n' "$raw" | awk -F': *' '/^gpu utilization/     {print $2; exit}' | tr -d '%')
    ren=$(printf '%s\n' "$raw" | awk -F': *' '/^renderer utilization/{print $2; exit}' | tr -d '%')
    til=$(printf '%s\n' "$raw" | awk -F': *' '/^tiler utilization/   {print $2; exit}' | tr -d '%')
    mem=$(printf '%s\n' "$raw" | awk -F': *' '/^memory in use/       {print $2; exit}')
  else
    # 与 x gpu stat 同源：ioreg PerformanceStatistics
    # Apple Silicon = AGXAccelerator；Intel Mac 用 IOAccelerator（含其子类）
    raw="$(ioreg -r -c IOAccelerator -l -w0 2>/dev/null || true)"
    gpu=$(printf '%s\n' "$raw" | grep -om1 '"Device Utilization %"=[0-9]*'  | cut -d= -f2)
    ren=$(printf '%s\n' "$raw" | grep -om1 '"Renderer Utilization %"=[0-9]*' | cut -d= -f2)  # 仅 Apple Silicon
    til=$(printf '%s\n' "$raw" | grep -om1 '"Tiler Utilization %"=[0-9]*'    | cut -d= -f2)  # 仅 Apple Silicon
    mem=$(printf '%s\n' "$raw" | grep -om1 '"In use system memory"=[0-9]*'   | cut -d= -f2 \
          | awk '{printf "%.0f MB", $1/1048576}')
    [ -z "$mem" ] && mem=$(printf '%s\n' "$raw" | grep -om1 '"gartUsedBytes"=[0-9]*' | cut -d= -f2 \
          | awk '{printf "%.0f MB", $1/1048576}')   # Intel Mac 显存占用
  fi
  printf '%s\t%s\t%s\t%s' "${gpu:-}" "${ren:-}" "${til:-}" "${mem:-}"
}

while :; do
  vals="$(sample_once)"   # "gpu\tren\til\tmem"，空字段保留为空串

  ts=$(date '+%Y-%m-%dT%H:%M:%S%z')
  now=$(date +%s)
  emit "$(printf '%s\t%s\t%s' "$ts" "$now" "$vals")"
  COUNT=$((COUNT + 1))

  [ "$DURATION" -gt 0 ] && [ $((now - START)) -ge "$DURATION" ] && break
  sleep "$INTERVAL"
done

finish
