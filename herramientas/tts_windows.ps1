param(
    [Parameter(Mandatory=$true)][string]$TextoArchivo,
    [string]$Salida = "",
    [int]$Velocidad = 0
)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'es*' } | Select-Object -First 1
if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }
$s.Rate = $Velocidad
$texto = [IO.File]::ReadAllText($TextoArchivo, [Text.Encoding]::UTF8)
if ($Salida) {
    $s.SetOutputToWaveFile($Salida)
    $s.Speak($texto)
    $s.Dispose()
} else {
    $s.Speak($texto)
    $s.Dispose()
}
