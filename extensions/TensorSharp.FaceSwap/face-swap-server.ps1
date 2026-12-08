# Run the unmodified TensorSharp.Server.Host with the face-swap extension attached.
#
#   .\face-swap-server.ps1 --config config/qwen-image-2.1.json --backend ggml_cuda --port 5000
#
# The extension is a hosting startup of the host: the script only names it to the host
# (ASPNETCORE_HOSTINGSTARTUPASSEMBLIES, and DOTNET_ADDITIONAL_DEPS for the host's dependency
# resolver) and then runs the host's own binary with the arguments given. Build first:
#
#   dotnet build TensorSharp.Server.Host/TensorSharp.Server.Host.csproj -c Release
#   dotnet build extensions/TensorSharp.FaceSwap/TensorSharp.FaceSwap.csproj -c Release
#
# The second build drops the extension into TensorSharp.Server.Host\bin. An ordinary start of
# the host (without the two variables) never loads it.
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ServerArguments
)

$ErrorActionPreference = "Stop"
$hostBin = Join-Path $PSScriptRoot "..\..\TensorSharp.Server.Host\bin"
$extension = Join-Path $hostBin "TensorSharp.FaceSwap.dll"
$deps = Join-Path $hostBin "TensorSharp.FaceSwap.deps.json"
if (-not (Test-Path -LiteralPath $extension) -or -not (Test-Path -LiteralPath $deps)) {
    throw "TensorSharp.FaceSwap is not in '$hostBin'. Build TensorSharp.Server.Host, then extensions/TensorSharp.FaceSwap."
}

$env:ASPNETCORE_HOSTINGSTARTUPASSEMBLIES = "TensorSharp.FaceSwap"
$env:DOTNET_ADDITIONAL_DEPS = $deps
& dotnet (Join-Path $hostBin "TensorSharp.Server.Host.dll") @ServerArguments
exit $LASTEXITCODE
