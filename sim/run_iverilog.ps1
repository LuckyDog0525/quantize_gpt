$ErrorActionPreference = "Stop"

$Root = Resolve-Path "$PSScriptRoot\.."
$OutDir = Join-Path $Root "sim\outputs"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

py -3.13 (Join-Path $Root "scripts\01_export_dot_product_vectors.py") `
    --config (Join-Path $Root "configs\dot_product_int8.json")
if ($LASTEXITCODE -ne 0) { throw "vector export failed" }

if (-not (Get-Command iverilog -ErrorAction SilentlyContinue)) {
    throw "iverilog was not found. Install Icarus Verilog or use another simulator."
}

if (-not (Get-Command vvp -ErrorAction SilentlyContinue)) {
    throw "vvp was not found. Install Icarus Verilog or use another simulator."
}

$VvpOut = Join-Path $OutDir "tb_dot_product.vvp"

iverilog -g2012 `
    -o $VvpOut `
    (Join-Path $Root "rtl\pe.sv") `
    (Join-Path $Root "rtl\dot_product.sv") `
    (Join-Path $Root "tb\tb_dot_product.sv")
if ($LASTEXITCODE -ne 0) { throw "iverilog compile failed" }

vvp $VvpOut
if ($LASTEXITCODE -ne 0) { throw "vvp simulation failed" }

py -3.13 (Join-Path $Root "scripts\02_compare_dot_product_output.py") `
    --manifest (Join-Path $Root "artifacts\vectors\dot_product\manifest.json") `
    --rtl-output (Join-Path $Root "sim\outputs\dot_product_out.txt")
if ($LASTEXITCODE -ne 0) { throw "RTL output comparison failed" }
