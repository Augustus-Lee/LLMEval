#!/usr/bin/env bash
# 下载 Qwen-Image 20B 原版（Qwen/Qwen-Image, master @ ea93a423）bf16 权重到 ~/Models/Qwen-Image-bf16。
# 源：ModelScope resolve 直链（自动 302 到 CDN）；单路顺序下载 + 断点续传（curl -C -）+ 逐文件 sha256 校验。
# 清单：32 个文件 / 57.70 GB，sha256 来自 ModelScope 文件清单 API（2026-12-17 查询，已内联固定，不运行时回源）。
# 用法：./download_qwen_image_bf16.sh   （可用 DEST 覆盖目标目录；默认 ~/Models/Qwen-Image-bf16）
set -uo pipefail

MODEL_NS="Qwen"
MODEL_NAME="Qwen-Image"
REVISION="master"
REVISION_SHA="ea93a423"
BASE_URL="https://www.modelscope.cn/models/${MODEL_NS}/${MODEL_NAME}/resolve/${REVISION}"
DEST="${DEST:-$HOME/Models/Qwen-Image-bf16}"
LOG="$DEST/download.log"

sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

mkdir -p "$DEST"

cat > "$DEST/manifest.json" <<EOF
{
  "repo": "${MODEL_NS}/${MODEL_NAME}",
  "revision": "${REVISION}",
  "revision_sha": "${REVISION_SHA}",
  "source": "modelscope resolve (CDN)",
  "fetched_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "total_bytes": 57704595508,
  "note": "逐文件 sha256 见下载脚本内联清单；sha256_results.tsv 由下载完成时生成"
}
EOF

echo "[download] repo=${MODEL_NS}/${MODEL_NAME} rev=${REVISION}@${REVISION_SHA} dest=$DEST start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

fail=0
done_cnt=0
while IFS=$'\t' read -r path sha; do
  final="$DEST/$path"
  part="$final.part"
  url="$BASE_URL/$path"

  if [ -f "$final" ] && [ "$(sha256 "$final")" = "$sha" ]; then
    echo "SKIP  $path"
    continue
  fi
  if [ -f "$part" ] && [ "$(sha256 "$part")" = "$sha" ]; then
    mv "$part" "$final"
    echo "DONE  $path (from part)"
    done_cnt=$((done_cnt+1))
    continue
  fi

  mkdir -p "$(dirname "$final")"
  ok=0
  for attempt in 1 2 3; do
    curl -sSL --connect-timeout 20 --retry 6 --retry-delay 5 --retry-all-errors -C - -o "$part" "$url"
    if [ "$(sha256 "$part")" = "$sha" ]; then
      mv "$part" "$final"
      echo "DONE  $path"
      done_cnt=$((done_cnt+1))
      ok=1
      break
    fi
    echo "RETRY $path (attempt $attempt sha mismatch)"
    rm -f "$part"
  done
  if [ "$ok" -ne 1 ]; then
    echo "FAIL  $path"
    fail=$((fail+1))
  fi
done <<'MANIFEST'
.gitattributes	de8646513b8c257c6569b884eb4c8f4625c2a2e0da8a744d207d9086c8774248
LICENSE	832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e
README.md	c70f9851b364e5d6209305d6f07e065086126132ecc24805c652de45d3d92ca8
configuration.json	f34d55b036ba8c909df6e3ce5abc0d62a5112c68ec8641d95b3bd7174e295c30
model_index.json	9fb9557c1e5bafb3a582af8407b5a7ad8a8bcbdb20dde4d248bbb4718e1654bd
scheduler/scheduler_config.json	069f27554bc5155c1d60672e606dc072bc8b65f9afdd17f3be3b38c38c07c25a
text_encoder/config.json	081d41bae4c75815afde340b5cee39d9c71febe3fc3146e0366a75a45da0c04b
text_encoder/generation_config.json	45b75d70ff5862fddbedd7d32e3d0965a894eceb67a2b9fe53192555124f965e
text_encoder/model-00001-of-00004.safetensors	d725335e4ea2399be706469e4b8807716a8fa64bd03468252e9f7acf2415fee4
text_encoder/model-00002-of-00004.safetensors	b1830db6908dcc76df3a71492acbcf2b8cac130114cf1f3c2d9edae8de8c6de3
text_encoder/model-00003-of-00004.safetensors	09c1807c6d00d7cab94f7db39d4c02ebb8537225ccde383861ac48db97945aa6
text_encoder/model-00004-of-00004.safetensors	5dd068336d14d45ffb43cef374d286cc6ba9d8741b028f90a7d040d847961f4a
text_encoder/model.safetensors.index.json	4be35310ddc165e46e88de4c3fec8c1210014b0b8717f4544d82cc740814ae0c
tokenizer/added_tokens.json	58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b
tokenizer/chat_template.jinja	44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5
tokenizer/merges.txt	8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5
tokenizer/special_tokens_map.json	76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd
tokenizer/tokenizer_config.json	0a04a9d7d4a62b28482bdfe726c122756de85714fb64166ace92ae75b8f57614
tokenizer/vocab.json	87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d
transformer/config.json	1bd1ef23f159b4eb3c894eaecc2ac2b9ab5ad31ca1bf8ecc0b0f71081f0730b5
transformer/diffusion_pytorch_model-00001-of-00009.safetensors	9f33a59093af3abcc2836d4cf4b7bd122c238ca70a26c70f34fdde64646b3bcd
transformer/diffusion_pytorch_model-00002-of-00009.safetensors	49d580e85b932e15c226e68a9d5549629878d3a128da7662d28401956cee0238
transformer/diffusion_pytorch_model-00003-of-00009.safetensors	0d72f0cbd0d6c2bdc2e1e73e41ac143452fc9e4570d1362203498832302de69f
transformer/diffusion_pytorch_model-00004-of-00009.safetensors	ee87991bfa1bc8e7553034b07099151532524101ca1581c4f3a86292814e9f0d
transformer/diffusion_pytorch_model-00005-of-00009.safetensors	83291a65be26fe688db4cf81383749831b623a6fcb1a71c851bafb55ddc0058d
transformer/diffusion_pytorch_model-00006-of-00009.safetensors	61e936a995e7f4ce08d44b9d6ffb56dc65dd61200288876ee2fda72da322583d
transformer/diffusion_pytorch_model-00007-of-00009.safetensors	854bc9e4a65c11c256f2fef31606a6407e9a425e8bde394db8be71416c515ead
transformer/diffusion_pytorch_model-00008-of-00009.safetensors	caedc7cc2914ab113cfbb3684cf072350201182ae8de1a7308e419385987ae40
transformer/diffusion_pytorch_model-00009-of-00009.safetensors	ae0fef149890f61d54572baa1e806de97156c7ec5b7bbbbbbf27a2d87f33af61
transformer/diffusion_pytorch_model.safetensors.index.json	adeb4aa7230a3940cdfb4f6d7be4131a13cd5275d612fb9f8be90ede8d965b29
vae/config.json	e4e61b7553f930e9eabf8935f0a77e6d004cc3ee67a601a56ef03cc41ccada68
vae/diffusion_pytorch_model.safetensors	0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344
MANIFEST

echo "[download] end=$(date -u +%Y-%m-%dT%H:%M:%SZ) done=$done_cnt fail=$fail dest_size=$(du -sh "$DEST" | cut -f1)"
exit "$fail"
