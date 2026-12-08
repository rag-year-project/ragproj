# Download official PDF manuals (Yarin's zone) into data/raw
# Run from the ragproj folder:  powershell -ExecutionPolicy Bypass -File scripts\download_yar.ps1
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$root = Split-Path -Parent $PSScriptRoot
$out  = Join-Path $root 'data\raw'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$ua = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36'
$files = [ordered]@{
  'YAR-01_Dreame_L40_Ultra_CE.pdf' = 'https://cdn.shopify.com/s/files/1/0302/5276/1220/files/R2562A-L40_s_Ultra_CE_SV_EL_PT_HE_AR_RU_ZH-HK_RO_FI.pdf?v=1752648176'
  'YAR-02_Roborock_S6_MaxV.pdf' = 'https://support.roborock.com/hc/article_attachments/900002924926'
  'YAR-03_Xiaomi_Robot_Vacuum_S10plus.pdf' = 'https://user-guide2024.cnbj1.mi-fds.com/user-guide2024/Russia/Robot%20Vacuum/Xiaomi%20Robot%20Vacuum%20S10+%20User%20Manual.pdf'
  'YAR-04_Roborock_H6.pdf' = 'https://support.roborock.com/hc/article_attachments/900002774006'
  'YAR-05_Polaris_PVCSDC_8001.pdf' = 'https://e52e3ee2-628b-49a9-9e26-e5a61fd72b20.selcdn.net/upload/iblock/b2a/7lpi3laqxc6l7h17slv79x3bp82guxvu.pdf'
  'YAR-06_Dreame_R20.pdf' = 'https://cdn.shopify.com/s/files/1/0302/5276/1220/files/V2312_R20_EN_DE_FR_IT_ES_RU_PL_NL_AR_HE_KK_UA_UZ.pdf?v=1723803041'
  'YAR-07_Haier_Coral_HSU-09HPL303.pdf' = 'https://haierproff.ru/lfm_files/shares/Coral%20On-Off/0011533986%E8%AF%B4%E6%98%8E%E4%B9%A6+6609B%E9%81%A5%E6%8E%A7%E5%99%A8+%E4%BF%84%E5%93%88%E5%8F%8C%E8%AF%AD%20%20SAA%E9%9D%A2%E6%9D%BF%20%E6%94%B9%E5%AE%A2%E6%88%B7%E5%9E%8B%E5%8F%B7-20250928.pdf'
  'YAR-08_Ballu_BSOI-10HN8_ERP.pdf' = 'https://rkcdn.ru/products/d6750b83-f60d-11f0-b8e1-00505601218a/src.pdf'
  'YAR-09_Ballu_BPAC-09_CP_N1_24Y.pdf' = 'https://rkcdn.ru/products/018783e3-bc84-11ef-b8dc-00505601218a/src.pdf'
  'YAR-10_Ballu_BIH-L-2.0.pdf' = 'https://rkcdn.ru/products/5b0d77e6-951e-11ea-9da0-ac162d7b6f40/src.pdf'
  'YAR-11_Ballu_BEC_EVI4-1500.pdf' = 'https://rkcdn.ru/products/b027a7cb-5610-11ee-b737-005056941658/src.pdf'
  'YAR-12_Boneco_U350.pdf' = 'https://www.boneco.com/cdn/shop/files/Manual_U350_Humidifier_Ultrasonic_BONECO_all_languages.pdf?v=16363772129219224591'
  'YAR-13_Ballu_UHB-1500.pdf' = 'https://rkcdn.ru/products/84f4ee03-6098-11ef-b8db-00505601218a/src.pdf'
  'YAR-14_Polaris_PUH_6060.pdf' = 'https://e52e3ee2-628b-49a9-9e26-e5a61fd72b20.selcdn.net/upload/iblock/bed/klswfgpdt54na4yl39nq9qvcmio7utt3.pdf'
}
$ok = 0
foreach ($name in $files.Keys) {
  $dest = Join-Path $out $name
  try {
    Invoke-WebRequest -Uri $files[$name] -OutFile $dest -UserAgent $ua -UseBasicParsing -MaximumRedirection 10
    $kb = [math]::Round((Get-Item $dest).Length / 1KB)
    Write-Host ("OK    {0}  ({1} KB)" -f $name, $kb)
    $ok++
  } catch {
    Write-Host ("FAIL  {0}  : {1}" -f $name, $_.Exception.Message) -ForegroundColor Red
  }
}
Write-Host ("Downloaded {0} of {1}" -f $ok, $files.Count)
