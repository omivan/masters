# usage: docx2pdf.ps1 <in.docx> <out.pdf>   (Word COM; opens a copy read-only)
param([string]$In, [string]$Out)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  $doc = $word.Documents.Open($In, $false, $true)
  $doc.SaveAs([ref]$Out, [ref]17)
  $doc.Close([ref]0)
  Write-Output "pdf: $Out"
} finally { $word.Quit() }
