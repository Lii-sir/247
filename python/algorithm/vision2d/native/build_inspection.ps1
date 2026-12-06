$ErrorActionPreference = 'Stop'
$target = 'x86_64-pc-windows-msvc'
$sysroot = & rustc --print sysroot
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$linker = Join-Path $sysroot "lib/rustlib/$target/bin/rust-lld.exe"
$build = New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot ('.build-' + [Guid]::NewGuid().ToString('N')))
try {
    $object = Join-Path $build.FullName 'inspection_2d.obj'
    $library = Join-Path $build.FullName 'inspection_2d.dll'
    & rustc --target $target --crate-type=lib --edition=2021 --emit=obj -C opt-level=3 -C panic=abort -o $object (Join-Path $PSScriptRoot 'inspection_2d.rs')
    if ($LASTEXITCODE -ne 0) { throw 'Rust compilation failed' }
    $exports = @('inspection_2d_abi_version', 'mask_statistics', 'union_patches', 'rank_patches', 'neighbor_groups', 'materialize_components', 'roi_counts', 'wire_ports', 'intersection_count', 'offset_points', 'chip_long_edge') | ForEach-Object { "/export:$_" }
    & $linker -flavor link /dll /noentry /nodefaultlib @exports "/out:$library" $object
    if ($LASTEXITCODE -ne 0) { throw 'DLL linking failed' }
    $destination = Join-Path $PSScriptRoot 'inspection_2d.dll'
    if (Test-Path -LiteralPath $destination) {
        [IO.File]::Replace($library, $destination, (Join-Path $build.FullName 'previous.dll'))
    } else { [IO.File]::Move($library, $destination) }
    Write-Output $destination
} finally {
    # Only remove files in this invocation's literal, workspace-local build directory.
    Get-ChildItem -LiteralPath $build.FullName -File | Remove-Item
    Remove-Item -LiteralPath $build.FullName
}
