# usage: doc2docx.ps1 <in.doc> <out.docx> <out.txt>   (Word COM; opens a copy read-only)
param([string]$In, [string]$OutDocx, [string]$OutTxt)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  $doc = $word.Documents.Open($In, $false, $true)
  $doc.SaveAs([ref]$OutDocx, [ref]16)
  $doc.SaveAs([ref]$OutTxt, [ref]7, [ref]$false, [ref]"", [ref]$false, [ref]"", [ref]$false, [ref]$false, [ref]$false, [ref]$false, [ref]$false, [ref]65001)
  $doc.Close([ref]0)
  Write-Output "ok: $OutDocx"
} finally { $word.Quit() }
