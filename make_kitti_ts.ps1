$SRC = "D:\XVO-main\data\KITTI"
$DST = "D:\XVO-main\data\KITTI_TS"

New-Item -ItemType Directory -Force -Path "$DST\sequences_jpg" | Out-Null
New-Item -ItemType Directory -Force -Path "$DST\poses"         | Out-Null

Copy-Item "$SRC\poses\*.txt" "$DST\poses\" -Force

$seqs = 0..10 | ForEach-Object { "{0:D2}" -f $_ }
foreach ($s in $seqs) {
  $srcDir = "$SRC\sequences\$s\image_2"
  $dstDir = "$DST\sequences_jpg\$s\image_2"
  New-Item -ItemType Directory -Force -Path $dstDir | Out-Null

  $srcCount = (Get-ChildItem "$srcDir\*.png" -ErrorAction SilentlyContinue | Measure-Object).Count
  Write-Host "SRC $s png=$srcCount"

  Get-ChildItem "$srcDir\*.png" -ErrorAction SilentlyContinue | ForEach-Object {
    $dstFile = Join-Path $dstDir $_.Name
    if (!(Test-Path $dstFile)) {
      cmd /c mklink /H "$dstFile" "$($_.FullName)" | Out-Null
    }
  }

  $dstCount = (Get-ChildItem "$dstDir\*.png" -ErrorAction SilentlyContinue | Measure-Object).Count
  Write-Host "DST $s png=$dstCount"
}

Write-Host "DONE. TSformer data root = $DST"