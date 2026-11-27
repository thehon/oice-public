#!/usr/bin/env bash
# Standard-track Java entries that pass the smoke, plus BlackMamba's data
# and the dl4j/nd4j jars ERHEA_PI and RHEA_PI ship beside themselves.
# Windows native jars are skipped. Linux natives come from Maven Central.
# The checksum file is third_party/comp_ais.sha256. Jars, data and deps
# stay untracked. Nothing here is added to run_java.sh's classpath.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root/third_party"
if command -v sha256sum >/dev/null; then sha() { sha256sum "$@"; }
else sha() { shasum -a 256 "$@"; }; fi

dest="comp_ais"
ai_dir="FightingICE7.1/data/ai"
data_dir="FightingICE7.1/data/aiData"
mkdir -p "$dest" "$ai_dir" "$data_dir"
cache="$(mktemp -d)"
trap 'rm -rf "$cache"' EXIT

fetch_zip() {
  local url="$1"
  local zip="$cache/$(basename "$url")"
  if [[ ! -f "$zip" ]]; then
    curl -fL --retry 3 -o "$zip" "$url"
  fi
  echo "$zip"
}

fetch_entry() {
  local file="$1" url="$2" member="$3"
  local zip
  if [[ -s "$dest/$file" ]]; then
    return
  fi
  zip="$(fetch_zip "$url")"
  unzip -p "$zip" "$member" > "$dest/$file"
  if ! unzip -tqq "$dest/$file"; then
    rm -f "$dest/$file"
    echo "not a jar: $file from $member" >&2
    exit 1
  fi
}

# Copy a directory out of the yearly zip. prefix is the directory inside
# the zip, without a trailing slash. Its contents land in dest_dir.
fetch_tree() {
  local dest_dir="$1" url="$2" prefix="$3"
  local zip
  if [[ -d "$dest_dir" ]] && find "$dest_dir" -type f -print -quit | grep -q .; then
    return
  fi
  zip="$(fetch_zip "$url")"
  mkdir -p "$cache/tree" "$dest_dir"
  unzip -qo "$zip" "${prefix}/*" -d "$cache/tree"
  cp -a "$cache/tree/$prefix/." "$dest_dir/"
}

# prefix is the jars-dl4j directory inside the yearly zip. Windows
# classifier jars are not copied. The two entries' sets differ (PILoss.jar).
fetch_deps() {
  local name="$1" url="$2" prefix="$3"
  local dest_dir="$dest/deps/$name"
  local zip
  if [[ -d "$dest_dir" ]] && find "$dest_dir" -name '*.jar' -print -quit | grep -q .; then
    return
  fi
  zip="$(fetch_zip "$url")"
  rm -rf "$cache/deps"
  mkdir -p "$cache/deps" "$dest_dir"
  unzip -qo "$zip" "${prefix}/*" -d "$cache/deps"
  find "$cache/deps/$prefix" -type f -name '*.jar' ! -name '*-windows-x86_64.jar' -exec cp {} "$dest_dir/" \;
}

# One Linux native jar, from Maven Central, Google mirror as the fallback.
fetch_native() {
  local dest_dir="$1" maven_path="$2"
  local file
  file="$(basename "$maven_path")"
  if [[ -s "$dest_dir/$file" ]]; then
    return
  fi
  mkdir -p "$dest_dir"
  curl -fL --retry 3 -o "$dest_dir/$file" "https://repo.maven.apache.org/maven2/$maven_path" \
    || curl -fL --retry 3 -o "$dest_dir/$file" "https://maven-central.storage-download.googleapis.com/maven2/$maven_path"
}

base="https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles"

# 2021 standard rank 1 BlackMamba  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/updated_2021Competition.zip
fetch_entry BlackMamba.jar "$base/updated_2021Competition.zip" "updated_2021Competition/AIs/BlackMamba/BlackMamba.jar"
fetch_tree "$dest/BlackMamba" "$base/updated_2021Competition.zip" "updated_2021Competition/AIs/BlackMamba/BlackMamba"
# 2021 standard rank 3 Thunder2021  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/updated_2021Competition.zip
fetch_entry Thunder2021.jar "$base/updated_2021Competition.zip" "updated_2021Competition/AIs/Thunder2021/Thunder2021.jar"
# 2020 standard rank 2 TeraThunder  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/2020Competition.zip
fetch_entry TeraThunder.jar "$base/2020Competition.zip" "2020Competition/2020final_AIs/02TeraThunder/TeraThunder.jar"
# 2019 standard rank 1 ReiwaThunder  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/2019Competition.zip
fetch_entry ReiwaThunder.jar "$base/2019Competition.zip" "2019Competition/AI_final/ReiwaThunder/ReiwaThunder.jar"
# 2018 standard rank 1 Thunder  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/2018Competition.zip
fetch_entry Thunder.jar "$base/2018Competition.zip" "2018Competition/Bots&Slides/Thunder/Thunder.jar"
# 2018 standard rank 2 KotlinTestAgent  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/2018Competition.zip
fetch_entry KotlinTestAgent.jar "$base/2018Competition.zip" "2018Competition/Bots&Slides/kotlintestagent/KotlinTestAgent.jar"
# 2018 standard rank 3 JayBot_GM  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/2018Competition.zip
fetch_entry JayBot_GM.jar "$base/2018Competition.zip" "2018Competition/Bots&Slides/JayBot_GM/JayBot_GM.jar"
# 2020 standard rank 1 ERHEA_PI  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/2020Competition.zip
fetch_entry ERHEA_PI.jar "$base/2020Competition.zip" "2020Competition/2020final_AIs/05ERHEA/ERHEA_PI.jar"
fetch_deps ERHEA_PI "$base/2020Competition.zip" "2020Competition/2020final_AIs/05ERHEA/Dependency/jars-dl4j"
# 2019 standard rank 2 RHEA_PI  https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/2019Competition.zip
fetch_entry RHEA_PI.jar "$base/2019Competition.zip" "2019Competition/AI_final/RHEA_PI/RHEA_PI.jar"
fetch_deps RHEA_PI "$base/2019Competition.zip" "2019Competition/AI_final/RHEA_PI/Dependency/jars-dl4j"

# libjnind4jcpu.so needs libmkldnn.so.0 and libmklml_intel.so at dlopen.
# Those are the linux classifiers of mkl-dnn 0.16-1.4.3 and mkl 2019.0-1.4.3,
# the versions javacpp-presets 1.4.3 published. openblas is the other native
# the nd4j-native pom names.
nd4j_native="org/nd4j/nd4j-native/1.0.0-beta3/nd4j-native-1.0.0-beta3-linux-x86_64.jar"
openblas_native="org/bytedeco/javacpp-presets/openblas/0.3.3-1.4.3/openblas-0.3.3-1.4.3-linux-x86_64.jar"
mkldnn_native="org/bytedeco/javacpp-presets/mkl-dnn/0.16-1.4.3/mkl-dnn-0.16-1.4.3-linux-x86_64.jar"
mkl_native="org/bytedeco/javacpp-presets/mkl/2019.0-1.4.3/mkl-2019.0-1.4.3-linux-x86_64.jar"
for name in ERHEA_PI RHEA_PI; do
  fetch_native "$dest/deps/$name" "$nd4j_native"
  fetch_native "$dest/deps/$name" "$openblas_native"
  fetch_native "$dest/deps/$name" "$mkldnn_native"
  fetch_native "$dest/deps/$name" "$mkl_native"
done

if ! sha -c comp_ais.sha256; then
  while read -r expected file; do
    if [[ -f "$file" ]] && ! echo "$expected  $file" | sha -c --status; then
      rm -f "$file"
      echo "Removed checksum-mismatched $file" >&2
    fi
  done < comp_ais.sha256
  exit 1
fi

# Shim entries are loaded from our jar in data/ai. The original stays in
# comp_ais so the shim can open it. tools/comp_shim/build.sh installs those.
shims="Thunder Thunder2021 TeraThunder JayBot_GM KotlinTestAgent ERHEA_PI RHEA_PI"
while read -r _expected file; do
  [[ -n "$file" ]] || continue
  # Dep jars live under comp_ais/deps/<name>/ and stay off data/ai.
  # The child loader opens them. comp_ais/*.jar is the opponent set.
  case "$file" in
    comp_ais/*.jar) ;;
    *) continue ;;
  esac
  base_name="$(basename "$file")"
  name="${base_name%.jar}"
  if [[ " $shims " == *" $name "* ]]; then
    continue
  fi
  cp "$file" "$ai_dir/$base_name"
done < comp_ais.sha256
rm -rf "$data_dir/BlackMamba"
mkdir -p "$data_dir/BlackMamba"
cp -a "$dest/BlackMamba/." "$data_dir/BlackMamba/"
echo ok
