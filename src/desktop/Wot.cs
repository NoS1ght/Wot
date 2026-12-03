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
                    var bundledPython = Path.Combine(package, @"python\python.exe");
                    var portable = File.Exists(bundledPython);
                    var python = portable ? bundledPython : File.ReadAllText(Path.Combine(package, "python.path")).Trim();
                    var script = Path.GetFullPath(Path.Combine(package,
                        portable ? @"v3\src\desktop\launch.py" : @"..\..\src\desktop\launch.py"));
                    var local = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Wot\Trial");
                    var sharedConfig = Path.Combine(package, ".env");
                    var config = portable && File.Exists(sharedConfig) ? sharedConfig :
                        Environment.GetEnvironmentVariable("WOT_SETTINGS_FILE") ?? Path.Combine(local, ".env");
                    if (portable && !File.Exists(config))
                    {
                        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(config)));
                        File.Copy(Path.Combine(package, "api-settings.example"), config);
                        MessageBox.Show("请在即将打开的配置文件里填写你自己的 API Key，保存后再次启动 Wot。",
                            "Wot · 首次使用", MessageBoxButtons.OK, MessageBoxIcon.Information);
                        Process.Start("notepad.exe", "\"" + config + "\"");
                        return 0;
                    }
                    var start = new ProcessStartInfo(python, "\"" + script + "\"") {
                        UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true,
                        WorkingDirectory = package, StandardErrorEncoding = System.Text.Encoding.UTF8
                    };
                    start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                    if (portable)
                    {
                        string installation;
                        using (var sha = System.Security.Cryptography.SHA256.Create())
                            installation = BitConverter.ToString(sha.ComputeHash(
                                System.Text.Encoding.UTF8.GetBytes(package.ToUpperInvariant()))).Replace("-", "").Substring(0, 16);
                        start.EnvironmentVariables["WOT_SETTINGS_FILE"] = config;
                        start.EnvironmentVariables["WOT_TIMING_SAMPLES"] = Path.Combine(package, "timing-samples.json");
                        start.EnvironmentVariables["WOT_DESKTOP_PORT"] = "8515";
                        start.EnvironmentVariables["WOT_LOG_DIRECTORY"] = Path.Combine(local, installation, "logs");
                        start.EnvironmentVariables["MEMORY_V3_RUNTIME"] = Path.Combine(package, @"v3\runtime");
                        start.EnvironmentVariables["V3_QWEN_PATH"] = Path.Combine(package, @"models\Qwen3-Embedding-0.6B");
                    }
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
