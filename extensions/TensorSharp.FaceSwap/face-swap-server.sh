#!/usr/bin/env bash
# Run the unmodified TensorSharp.Server.Host with the face-swap extension attached.
#
#   extensions/TensorSharp.FaceSwap/face-swap-server.sh --config config/qwen-image-2.1.json --backend ggml_cuda --port 5000
#
# The extension is a hosting startup of the host: the script only names it to the host
# (ASPNETCORE_HOSTINGSTARTUPASSEMBLIES, and DOTNET_ADDITIONAL_DEPS for the host's dependency
# resolver) and then runs the host's own binary with the arguments given. Build first:
#
#   dotnet build TensorSharp.Server.Host/TensorSharp.Server.Host.csproj -c Release
#   dotnet build extensions/TensorSharp.FaceSwap/TensorSharp.FaceSwap.csproj -c Release
#
# The second build drops the extension into TensorSharp.Server.Host/bin. An ordinary start of
# the host (without the two variables) never loads it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
host_bin="$here/../../TensorSharp.Server.Host/bin"
[ -f "$host_bin/TensorSharp.FaceSwap.dll" ] && [ -f "$host_bin/TensorSharp.FaceSwap.deps.json" ] || {
  echo "TensorSharp.FaceSwap is not in $host_bin. Build TensorSharp.Server.Host, then extensions/TensorSharp.FaceSwap." >&2
  exit 1
}

export ASPNETCORE_HOSTINGSTARTUPASSEMBLIES="TensorSharp.FaceSwap"
export DOTNET_ADDITIONAL_DEPS="$(cd "$host_bin" && pwd)/TensorSharp.FaceSwap.deps.json"
exec dotnet "$host_bin/TensorSharp.Server.Host.dll" "$@"
