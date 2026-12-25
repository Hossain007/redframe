if [ -z "${BLOOD_CC:-}" ] && ! command -v clang >/dev/null && [ "$(uname -sm)" = "Linux x86_64" ]; then
    export BLOOD_CC="$PWD/llvm19-driver.py"
fi
