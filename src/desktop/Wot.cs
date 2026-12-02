using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Windows.Forms;

internal static class Wot
{
    [STAThread]
    private static int Main()
    {
        try
        {
            using (var startup = new Mutex(false, @"Local\Wot.Desktop.Startup"))
            {
                try { if (!startup.WaitOne(TimeSpan.FromSeconds(60))) return 1; }
                catch (AbandonedMutexException) { /* The previous launcher exited. */ }
                try
                {
                    var package = AppDomain.CurrentDomain.BaseDirectory;
                    var python = File.ReadAllText(Path.Combine(package, "python.path")).Trim();
                    var script = Path.GetFullPath(Path.Combine(package, @"..\..\src\desktop\launch.py"));
                    var start = new ProcessStartInfo(python, "\"" + script + "\"") {
                        UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true,
                        WorkingDirectory = package, StandardErrorEncoding = System.Text.Encoding.UTF8
                    };
                    start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                    using (var child = Process.Start(start))
                    {
                        var error = child.StandardError.ReadToEnd();
                        child.WaitForExit();
                        if (child.ExitCode != 0)
                            throw new InvalidOperationException(error.Trim());
                    }
                }
                finally { startup.ReleaseMutex(); }
            }
            return 0;
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "Wot 启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
