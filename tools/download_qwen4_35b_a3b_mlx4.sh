#!/usr/bin/env bash
# 下载 Qwen4-35B-A3B Splash 评测权重（MLX 4bit 主模型 + DFlash2 草稿）到 ~/Models/splash/。
# 源：ModelScope resolve 直链（自动 302 到 CDN）；WORKERS 路并行（默认 3）+ 断点续传（curl -C -）
#     + 低速熔断（60s 低于 10KB/s 即断开重试）+ 逐文件 sha256 校验。
# 清单：主模型 20 文件 / 29.97 GiB（master @ 40ce256a），草稿 6 文件 / 0.74 GiB（master @ a8af1e1f）。
# sha256 来自 ModelScope 文件清单 API（2026-12-28 查询，已内联固定，不运行时回源）。
# 用法：./download_qwen4_35b_a3b_mlx4.sh   （DEST_ROOT 覆盖目标根目录，默认 ~/Models/splash；WORKERS 覆盖并行数）
set -uo pipefail

REVISION="master"
DEST_ROOT="${DEST_ROOT:-$HOME/Models/splash}"
WORKERS="${WORKERS:-3}"

sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

# fetch_file <base_url> <dest> <path> <sha>：下载并校验单文件，结果追加 dest/sha256_results.tsv
fetch_file() {
  local base_url="$1" dest="$2" path="$3" sha="$4"
  local final="$dest/$path" part="$dest/$path.part" url="$base_url/$path"

  if [ -f "$final" ] && [ "$(sha256 "$final")" = "$sha" ]; then
    echo "SKIP  $path"
    printf '%s\t%s\tOK\n' "$path" "$sha" >> "$dest/sha256_results.tsv"
    return 0
  fi
  if [ -f "$part" ] && [ "$(sha256 "$part")" = "$sha" ]; then
    mv "$part" "$final"
    echo "DONE  $path (from part)"
    printf '%s\t%s\tOK\n' "$path" "$sha" >> "$dest/sha256_results.tsv"
    return 0
  fi

  mkdir -p "$(dirname "$final")"
  local attempt rc
  for attempt in $(seq 1 40); do
    curl -sSL --connect-timeout 20 --retry 6 --retry-delay 5 --retry-all-errors \
      --speed-limit 10240 --speed-time 60 -C - -o "$part" "$url"
    rc=$?
    if [ "$(sha256 "$part")" = "$sha" ]; then
      mv "$part" "$final"
      echo "DONE  $path"
      printf '%s\t%s\tOK\n' "$path" "$sha" >> "$dest/sha256_results.tsv"
      return 0
    fi
    if [ "$rc" -eq 0 ]; then
      # 传输完整但校验失败：文件损坏，删掉重下
      echo "RETRY $path (attempt $attempt complete but sha mismatch, reset)"
      rm -f "$part"
    else
      # 传输中断：part 是有效前缀，保留并续传
      echo "RESUME $path (attempt $attempt interrupted rc=$rc, keep part)"
    fi
  done
  echo "FAIL  $path"
  printf '%s\t%s\tFAIL\n' "$path" "$sha" >> "$dest/sha256_results.tsv"
  return 1
}

# download_repo <ns/name> <revision_sha> <dest>；清单从 stdin 读取（path<TAB>sha256），WORKERS 路并行
download_repo() {
  local repo="$1" rev_sha="$2" dest="$3"
  local base_url="https://www.modelscope.cn/models/${repo}/resolve/${REVISION}"
  mkdir -p "$dest"

  cat > "$dest/manifest.json" <<EOF
{
  "repo": "${repo}",
  "revision": "${REVISION}",
  "revision_sha": "${rev_sha}",
  "source": "modelscope resolve (CDN)",
  "fetched_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "workers": ${WORKERS},
  "note": "逐文件 sha256 见下载脚本内联清单；sha256_results.tsv 由下载完成时生成"
}
EOF

  echo "[download] repo=${repo} rev=${REVISION}@${rev_sha:0:8} dest=$dest workers=$WORKERS start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  : > "$dest/sha256_results.tsv"

  local tmpdir
  tmpdir="$(mktemp -d)"
  cat > "$tmpdir/all.tsv"
  awk -v n="$WORKERS" -v dir="$tmpdir" '{print > (dir "/chunk_" (NR % n))}' "$tmpdir/all.tsv"

  local i
  for i in $(seq 0 $((WORKERS-1))); do
    [ -f "$tmpdir/chunk_$i" ] || continue
    (
      fail=0
      while IFS=$'\t' read -r path sha; do
        fetch_file "$base_url" "$dest" "$path" "$sha" || fail=$((fail+1))
      done < "$tmpdir/chunk_$i"
      echo "$fail" > "$tmpdir/fail_$i"
    ) >> "$dest/download_workers.log" 2>&1 &
  done
  wait

  local total_fail=0
  for i in $(seq 0 $((WORKERS-1))); do
    [ -f "$tmpdir/fail_$i" ] && total_fail=$((total_fail + $(cat "$tmpdir/fail_$i")))
  done
  rm -rf "$tmpdir"

  echo "[download] repo=${repo} end=$(date -u +%Y-%m-%dT%H:%M:%SZ) fail=$total_fail dest_size=$(du -sh "$dest" | cut -f1)"
  return "$total_fail"
}

total_fail=0

download_repo "mlx-community/Qwen4-35B-A3B-4bit" "40ce256aaa190ebdccc9b04cdacebfd1c1617181" \
  "$DEST_ROOT/Qwen4-35B-A3B-4bit" <<'MANIFEST'
.gitattributes	247a3cfc672484dd40bdf07af0f83ee7a4457e9a995dadb47eedc36c630103b6
README.md	f4f0d108ce1fb1bc53ca23d49530527f068169ad09ee85dec8234e1afd87b09a
chat_template.jinja	33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0
config.json	437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db
configuration.json	625c81a3527ce4f7a739854b431f380a987dc4af5e07e099b568e50e2e3b248c
generation_config.json	fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc
merges.txt	c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd
model-00001-of-00007.safetensors	5e92b2bce2d6d16b1109e88368a5a9719742e28a30ff00ebe3d8fa8715ffaa46
model-00002-of-00007.safetensors	6394247eb54b945dd0d29cd29fc77a26573575d419c73c8b8075d63b89e89cbd
model-00003-of-00007.safetensors	677267e5808516df50aacf7ea9b388156901aac6b70c77a781708c6fe4c421bd
model-00004-of-00007.safetensors	cab1e494c925968c31be7502034576f4046c26e71fc23ee6f59a40063317c229
model-00005-of-00007.safetensors	cce33105d02b5ce64e8d4d45ddda0e90c760be25c1c683255510d903691ba8c2
model-00006-of-00007.safetensors	27fecdee1a97dc43e943c2541e0989b3e23c1c977df691f3a7332986e0ce62bc
model-00007-of-00007.safetensors	dc74cdf43a2e5f072801154001fe05b290117a73d8d6def012bfe8b3ade488a3
model.safetensors.index.json	4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d
preprocessor_config.json	d97bcdfe0b0a01e46f7c4e6d550d4595983fac843aefbcab943c6aab927a590c
tokenizer.json	acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
tokenizer_config.json	316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9
video_preprocessor_config.json	3c916525051d7301c1fb55589edabb7350826f5fda53501d006b97d069bc7bc0
vocab.json	af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42
MANIFEST
total_fail=$((total_fail + $?))

download_repo "RadixArk/Qwen4-35B-A3B-Dflash2" "a8af1e1f097223bbf02d3153d1921ff43463fc82" \
  "$DEST_ROOT/Qwen4-35B-A3B-DFlash2" <<'MANIFEST'
.gitattributes	247a3cfc672484dd40bdf07af0f83ee7a4457e9a995dadb47eedc36c630103b6
LICENSE	a627d1cd8b9abccee0c3ac29ad065ca794927b6c3b5e88680dbc0c9c8655c075
README.md	326c15966794cc99291f2d9236fdd29912b8cea5ef6c1b1098c8bac00447ce13
config.json	62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f
configuration.json	f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9
model.safetensors	50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d
MANIFEST
total_fail=$((total_fail + $?))

echo "[download] ALL end=$(date -u +%Y-%m-%dT%H:%M:%SZ) total_fail=$total_fail"
exit "$total_fail"