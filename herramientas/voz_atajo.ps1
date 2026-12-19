# Atajo global de voz (push-to-talk) para IA Local: Ctrl+Alt+V
# Al pulsar el atajo lanza en segundo plano: python voz.py --pulsar
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$py = 'C:\Users\gaele\AppData\Local\Programs\Python\Python311\python.exe'
$script = 'C:\Users\gaele\IA-Local\herramientas\voz.py'
$wd = 'C:\Users\gaele\IA-Local'
$log = 'C:\AI\logs_voz_atajo.txt'

$src = @"
using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;
public class VozHotKeyForm : Form {
    [DllImport("user32.dll")] static extern bool RegisterHotKey(IntPtr hWnd, int id, uint fsModifiers, uint vk);
    [DllImport("user32.dll")] static extern bool UnregisterHotKey(IntPtr hWnd, int id);
    const int WM_HOTKEY = 0x0312;
    const uint MOD_ALT = 0x0001, MOD_CONTROL = 0x0002, MOD_NOREPEAT = 0x4000;
    private readonly string py, script, wd, log;
    public VozHotKeyForm(string py, string script, string wd, string log) {
        this.py = py; this.script = script; this.wd = wd; this.log = log;
        FormBorderStyle = FormBorderStyle.None;
        ShowInTaskbar = false;
        ShowIcon = false;
        WindowState = FormWindowState.Minimized;
        StartPosition = FormStartPosition.Manual;
        Location = new System.Drawing.Point(-32000, -32000);
        Load += (s, e) => {
            bool ok = RegisterHotKey(Handle, 1, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 0x56);
            File.AppendAllText(log, DateTime.Now.ToString("s") + " registro=" + ok + Environment.NewLine);
        };
        FormClosed += (s, e) => UnregisterHotKey(Handle, 1);
    }
    protected override void WndProc(ref Message m) {
        if (m.Msg == WM_HOTKEY && m.WParam.ToInt32() == 1) {
            try {
                var psi = new ProcessStartInfo(py, "\"" + script + "\" --pulsar");
                psi.WorkingDirectory = wd;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                psi.UseShellExecute = false;
                Process.Start(psi);
                File.AppendAllText(log, DateTime.Now.ToString("s") + " hotkey -> voz.py --pulsar" + Environment.NewLine);
            } catch (Exception ex) {
                File.AppendAllText(log, DateTime.Now.ToString("s") + " error " + ex.Message + Environment.NewLine);
            }
        }
        base.WndProc(ref m);
    }
}
"@

Add-Type -TypeDefinition $src -ReferencedAssemblies System.Windows.Forms, System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()
$form = New-Object VozHotKeyForm($py, $script, $wd, $log)
[System.Windows.Forms.Application]::Run($form)
