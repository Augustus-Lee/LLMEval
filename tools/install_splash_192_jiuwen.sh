#!/usr/bin/env bash
# 在 jiuwen 上安装 splash 1.9.2：经 gh-proxy 断点续传下载 bottle，sha256 命中后离线 brew upgrade。
# GitHub 直连不可达、gh-proxy 限速（~几十 KB/s），故用「每轮限时 + -C - 续传 + 低速熔断」循环累积字节。
# 用法（远端）：nohup bash install_splash_192_jiuwen.sh > ~/Models/splash/splash_install.log 2>&1 &
set -uo pipefail

VER="1.9.2"
BOTTLE_SHA="56b38aa36dc67952d5297921a9dc4b88fc6a9131f8abac72162716e386348d9b"
CACHE="$HOME/Library/Caches/Homebrew/downloads/6b445a6c986a3a24a9f50a5dd2ff640938615336dc08944834504784f2105e01--splash-${VER}.arm64_tahoe.bottle.tar.gz"
URL="https://gh-proxy.com/https://github.com/incoai/splash/releases/download/${VER}/splash-${VER}.arm64_tahoe.bottle.tar.gz"
export HOMEBREW_NO_AUTO_UPDATE=1

sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

echo "[install] start=$(date -u +%Y-%m-%dT%H:%M:%SZ) cache=$CACHE"

# 已有完整且校验通过的缓存则直接跳到安装
if [ -f "$CACHE" ] && [ "$(sha256 "$CACHE")" = "$BOTTLE_SHA" ]; then
  echo "[install] cache already complete and verified"
else
  # 清掉可能的 .incomplete 锁残留（本任务自有产物）
  rm -f "${CACHE}.incomplete"
  ok=0
  attempt=0
  # gh-proxy 间歇可用：在 BUDGET_S 预算内循环续传，直到 sha256 命中（不设固定轮数上限）
  BUDGET_S="${BUDGET_S:-21600}"   # 默认 6 小时
  DEADLINE=$(( $(date +%s) + BUDGET_S ))
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    attempt=$((attempt+1))
    sz=$( [ -f "$CACHE" ] && stat -f%z "$CACHE" || echo 0 )
    echo "[install] attempt=$attempt have=${sz}B $(date -u +%H:%M:%SZ)"
    curl -sSL --connect-timeout 12 --retry 2 --retry-delay 2 \
      --speed-limit 10240 --speed-time 60 -C - -m 900 -o "$CACHE" "$URL"
    if [ -f "$CACHE" ] && [ "$(sha256 "$CACHE")" = "$BOTTLE_SHA" ]; then
      echo "[install] download complete, sha256 OK"
      ok=1
      break
    fi
    echo "[install] not complete yet, resume next round"
    sleep 5
  done
  if [ "$ok" -ne 1 ]; then
    echo "[install] FAIL: download did not complete within ${BUDGET_S}s budget"
    exit 1
  fi
fi

echo "[install] brew upgrade start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
brew upgrade incoai/tap/splash 2>&1 | tail -25
echo "[install] splash version: $(/opt/homebrew/bin/splash --version 2>&1)"
echo "[install] end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"