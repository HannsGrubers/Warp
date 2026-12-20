// Warp for Windows x64. The public build carries the application and Python.
// Its first launch installs verified third-party packages beside the executable.
using System;
using System.Text;
using System.IO;
using System.IO.Compression;
using System.Diagnostics;
using System.Reflection;
using System.Windows.Forms;
using System.Threading;
using System.Security.Cryptography;
using System.Drawing;
using System.Globalization;

[assembly:AssemblyTitle("Warp")]
[assembly:AssemblyDescription("Warp Aligns and Reconstructs Places")]
[assembly:AssemblyProduct("Warp")]
[assembly:AssemblyCompany("Warp")]
[assembly:AssemblyVersion("1.15.2.0")]
[assembly:AssemblyFileVersion("1.15.2.0")]
internal sealed class Welcome : Form
{
    private readonly Label status;
    private readonly Panel fill;
    private readonly Panel rail;
    private bool done;
    public bool Cancelled { get; private set; }
    private readonly Button cancel;

    public Welcome()
    {
        AutoScaleMode = AutoScaleMode.Dpi;
        AutoScaleDimensions = new SizeF(96, 96);
        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(408, 151);
        BackColor = Color.FromArgb(38, 38, 38);
        ForeColor = Color.White;
        Text = "Warp";
        ShowInTaskbar = true;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        var brand =
            new Label { Text = "Warp", Location = new Point(81, 22), AutoSize = true,
                        Font = new Font("Segoe UI Semibold", 17f), ForeColor = Color.WhiteSmoke };
        var icon = new PictureBox { Image = Icon.ToBitmap(), SizeMode = PictureBoxSizeMode.Zoom,
                                    Location = new Point(28, 23), Size = new Size(40, 40) };
        status = new Label { Text = "Starting the workspace…", Location = new Point(28, 83),
                             Size = new Size(274, 24), AutoEllipsis = true, Font = new Font("Segoe UI", 10f),
                             ForeColor = Color.FromArgb(199, 200, 202) };
        rail = new Panel { BackColor = Color.FromArgb(20, 20, 20), Location = new Point(30, 116),
                           Size = new Size(348, 4) };
        fill = new Panel { BackColor = Color.FromArgb(104, 156, 224), Size = new Size(1, 4) };
        var subtitle =
            new Label { Text = "Warp Aligns and Reconstructs Places", Location = new Point(83, 52),
                        AutoSize = true, Font = new Font("Segoe UI", 9f),
                        ForeColor = Color.FromArgb(184, 198, 211) };
        rail.Controls.Add(fill);
        cancel = new Button { Text = "Cancel", Location = new Point(306, 79), Visible = false,
                              Size = new Size(72, 26), FlatStyle = FlatStyle.Flat, ForeColor = Color.WhiteSmoke };
        cancel.Click += delegate { Cancelled = true; };
        Controls.AddRange(new Control[] { icon, brand, subtitle, status, rail, cancel });
        FormClosing += delegate(object sender, FormClosingEventArgs e)
        {
            if (!done) {
                e.Cancel = true;
                if (cancel.Visible) Cancelled = true;
            }
        };
    }

    public void UpdateProgress(string text, double fraction)
    {
        status.Text = text;
        fill.Width = (int)Math.Round(rail.Width * Math.Max(0.0, Math.Min(1.0, fraction)));
        Application.DoEvents();
    }

    public void AllowCancel(bool value) { cancel.Visible = value; }

    public void Finish()
    {
        done = true;
        Close();
        Dispose();
    }
}

internal static class Launcher
{
    static readonly string Base = AppDomain.CurrentDomain.BaseDirectory;
    static bool Silent = false;
    static bool CanInstall = false;
    static Welcome splash;

    static void Progress(string message, double fraction)
    {
        if (splash != null)
            splash.UpdateProgress(message, fraction);
    }

    static void Hide()
    {
        if (splash != null)
        {
            splash.Finish();
            splash = null;
        }
    }

    static string Quote(string argument)
    {
        // Windows argv escaping protects literal quotes and trailing backslashes.
        StringBuilder quoted = new StringBuilder("\"");
        int count = 0;
        foreach (char ch in argument)
        {
            if (ch == '\\')
            {
                count++;
                continue;
            }
            if (ch == '"')
                quoted.Append('\\', 2 * count + 1);
            else
                quoted.Append('\\', count);
            count = 0;
            quoted.Append(ch);
        }
        return quoted.Append('\\', 2 * count).Append('"').ToString();
    }

    // Fast startup check for essential files. The full resource hash is checked
    // during extraction, not on every launch of an already prepared runtime.
    static bool HasRequiredFiles(string root)
    {
        foreach (string relativePath in new string[] {
                     @"runtime\pythonw.exe", @"runtime\python.exe", @"runtime\python312.dll",
                     @"runtime\Lib\site-packages\PySide6\Qt6Core.dll", @"app\studio.py",
                     @"app\worker.py", @"app\solver\engine\WarpPoseWorker.exe",
                     @"app\solver\warp_align\wide_lens.py", @"runtime\python312.zip",
                     @"gpu\nvidia\cuda_runtime\bin\nvrtc64_120_0.dll",
                     @"gpu\nvidia\cuda_runtime\bin\cudart64_12.dll",
                     @"tools\brush_app.exe", @"tools\colmap\bin\colmap.exe", @"assets\studio.qss",
                     @"assets\project.comp", @"assets\pick.frag", @"assets\overlap.frag",
                     @"assets\markers.vert", @"assets\markers.frag", @"app\editor.py",
                     @"app\edit_session.py", @"app\edit_model.py", @"app\edit_file.py",
                     @"app\edit_transform.py", @"app\edit_tools.py", @"app\edit_widgets.py",
                     @"app\edit_pick.py", @"app\edit_volume.py", @"app\volume_gizmo.py",
                     @"app\volume_tool.py", @"app\volume_draw.py",
                     @"app\warp_mcp.py", @"app\job_spec.py", @"app\job_runner.py",
                     @"app\automation\adapter.py", @"app\automation\service.py",
                     @"runtime\mcp\mcp\__init__.py"
                 })
        {
            if (!File.Exists(Path.Combine(root, relativePath)))
                return false;
        }
        return true;
    }
#if BUNDLE
    static string Digest(Stream stream)
    {
        using (var sha = SHA256.Create())
        {
            return BitConverter.ToString(sha.ComputeHash(stream))
                .Replace("-", "")
                .ToLowerInvariant();
        }
    }

    static bool Ready(string root)
    {
        var marker = Path.Combine(root, "ready.txt");
        return File.Exists(marker) && File.ReadAllText(marker).Trim() == Payload.Sha &&
               HasRequiredFiles(root);
    }

    // Setup only reads dependency locations and hashes inside the hash-checked
    // payload. A user-provided offline folder can supply archives, never code
    // that changes the installer or overrides its expected hashes.
    static void InstallDependencies(string stage, string cache, bool offline)
    {
        string command = "-I -B -u -X utf8 " + Quote(Path.Combine(stage, "runtime.py"))
                         + " " + Quote(cache) + (offline ? " --offline" : "");
        var start = new ProcessStartInfo(Path.Combine(stage, @"runtime\python.exe"), command) {
            CreateNoWindow = true, WorkingDirectory = stage, UseShellExecute = false,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        start.EnvironmentVariables.Remove("PYTHONPATH");
        start.EnvironmentVariables.Remove("PYTHONHOME");
        string message = null;
        var errors = new StringBuilder();
        using (var installer = new Process { StartInfo = start })
        {
            installer.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) {
                if (e.Data != null) Interlocked.Exchange(ref message, e.Data);
            };
            installer.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) {
                if (e.Data != null && errors.Length < 1500) errors.AppendLine(e.Data);
            };
            if (splash != null) splash.AllowCancel(true);
            Progress("Checking installation packages…", .08);
            if (!installer.Start()) throw new IOException("Could not start the package installer.");
            installer.BeginOutputReadLine();
            installer.BeginErrorReadLine();
            while (!installer.WaitForExit(90))
            {
                string update = Interlocked.Exchange(ref message, null);
                int split = update == null ? -1 : update.IndexOf(' ');
                int percent;
                if (split > 0 && int.TryParse(update.Substring(0,split),out percent))
                    Progress(update.Substring(split+1), .08 + .86 * percent / 100.0);
                if (splash != null)
                {
                    Application.DoEvents();
                    if (splash.Cancelled)
                    {
                        if (!installer.HasExited) installer.Kill();
                        installer.WaitForExit();
                        throw new OperationCanceledException();
                    }
                }
            }
            installer.WaitForExit(); // Drain both redirected streams before inspecting the result.
            if (splash != null) splash.AllowCancel(false);
            if (installer.ExitCode != 0)
                throw new IOException("Package setup failed. " + errors.ToString().Trim());
        }
    }

    static void Unpack(string stage)
    {
        string prefix = Path.GetFullPath(stage).TrimEnd('\\') + "\\";
        Progress("Verifying Warp…", .03);
        using (var stream =
                   Assembly.GetExecutingAssembly().GetManifestResourceStream("WarpPayload"))
        {
            if (stream == null || Digest(stream) != Payload.Sha)
                throw new InvalidDataException("The application payload is incomplete or damaged.");
            stream.Position = 0;
            using (var zip = new ZipArchive(stream, ZipArchiveMode.Read))
            {
                long total = 0, written = 0;
                foreach (var item in zip.Entries)
                    total += item.Length;
                Stopwatch clock = Stopwatch.StartNew();
                byte[] data = new byte[262144];
                foreach (var item in zip.Entries)
                {
                    string name = item.FullName.Replace('/', '\\');
                    string dest = Path.GetFullPath(Path.Combine(stage, name));
                    if (name.Contains(":") ||
                        !dest.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("Invalid package member.");
                    if (String.IsNullOrEmpty(item.Name))
                    {
                        Directory.CreateDirectory(dest);
                        continue;
                    }
                    Directory.CreateDirectory(Path.GetDirectoryName(dest));
                    using (var src = item.Open()) using (
                        var dst =
                            new FileStream(dest, FileMode.CreateNew, FileAccess.Write,
                                           FileShare.None, 262144, FileOptions.SequentialScan))
                    {
                        int n;
                        while ((n = src.Read(data, 0, data.Length)) != 0)
                        {
                            dst.Write(data, 0, n);
                            written += n;
                            if (clock.ElapsedMilliseconds > 65)
                            {
                                double fraction = (double)written / total;
                                Progress("Preparing local tools      " + (int)(100 * fraction) +
                                             "%",
                                         .03 + .05 * fraction);
                                clock.Restart();
                            }
                        }
                        if (dst.Length != item.Length)
                            throw new InvalidDataException("File did not expand correctly: " +
                                                           name);
                    }
                }
                if (written != total)
                    throw new InvalidDataException("Unexpected runtime contents.");
            }
        }
    }

    // No existing project or runtime is modified. Publish the new runtime
    // only after setup succeeds and all critical components are in place.
    static void InstallPayload(string runtime, string root)
    {
        string cache = Path.Combine(Base, "Warp packages");
        bool offline = Directory.Exists(cache);
        if (!CanInstall)
            throw new IOException("Run Warp.exe --prepare-runtime before using this command.");
        if (!offline && !Silent)
        {
            var answer = MessageBox.Show(splash,
                "Warp needs " + Payload.DownloadMiB + " MiB of additional components from PyPI and the " +
                "official COLMAP and Brush releases on GitHub.\n\n" +
                "Keep about 3 GB free in this folder. Once installed, Warp can run offline. " +
                "Your photos and video stay on your computer.\n\nDownload and install these components?",
                "Set up Warp", MessageBoxButtons.OKCancel, MessageBoxIcon.Information);
            if (answer != DialogResult.OK) throw new OperationCanceledException();
        }
        string stage = Path.Combine(runtime, "new-" + Guid.NewGuid().ToString("N").Substring(0, 16));
        Directory.CreateDirectory(stage);
        try
        {
            Unpack(stage);
            if (!offline) cache = Path.Combine(stage, "downloads");
            InstallDependencies(stage, cache, offline);
            if (!HasRequiredFiles(stage)) throw new InvalidDataException("Missing runtime files.");
            if (!offline && Directory.Exists(cache)) Directory.Delete(cache, true);
            File.WriteAllText(Path.Combine(stage, "ready.txt"), Payload.Sha);
            Directory.Move(stage, root);
        }
        finally
        {
            // This is the private, randomly named installation directory only.
            // Never clean the adjacent offline package cache or an earlier build.
            if (Directory.Exists(stage))
                try { Directory.Delete(stage, true); } catch (IOException) { }
        }
    }

    // Serialise first launch for the same archive. Two different builds can coexist
    // while an older fit is still running from its own versioned runtime.
    static string Expand()
    {
        var runtime = Path.Combine(Base, "Warp Runtime");
        var version = Assembly.GetExecutingAssembly().GetName().Version.ToString(3);
        var root = Path.Combine(runtime, version + "-" + Payload.Sha.Substring(0, 12));
        if (Ready(root))
            return root;
        Directory.CreateDirectory(runtime);
        using (var mutex = new Mutex(false, @"Local\Warp-" + Payload.Sha.Substring(0, 16)))
        {
            bool acquired = false;
            try
            {
                try
                {
                    while (!(acquired = mutex.WaitOne(150)))
                    {
                        Progress("Waiting for the local runtime…", .05);
                    }
                }
                catch (AbandonedMutexException)
                {
                    acquired = true;
                }
                if (Ready(root))
                    return root;
                if (Directory.Exists(root))
                {
                    // Preserve an incomplete runtime and try one separate recovery directory.
                    root += "-restored";
                    if (Ready(root))
                        return root;
                    if (Directory.Exists(root))
                        throw new IOException("The local runtime is incomplete. Move Warp.exe to " +
                                              "a new writable folder and launch it again.");
                }
                InstallPayload(runtime, root);
                return root;
            }
            finally
            {
                if (acquired)
                    mutex.ReleaseMutex();
            }
        }
    }
#endif
    // Base holds user projects and settings. root holds the matching Python runtime,
    // tools and source. Keep those locations distinct for the single-file build.
    static bool Automation(string[] argv)
    {
        if (argv.Length == 0) return false;
        switch (argv[0])
        {
            case "--prepare-runtime":
            case "--mcp":
            case "--mcp-init":
            case "--mcp-status":
            case "--job-host":
            case "--stop-job-host":
                return true;
            default: return false;
        }
    }

    // The GUI executable is a Windows subsystem binary. Explicitly forward
    // byte streams without a console, text encoding, buffering or a BOM.
    // The adapter, never the worker, has sole ownership of protocol stdout.
    static Thread Pump(Stream input, Stream output, bool close)
    {
        var thread = new Thread(delegate()
        {
            try
            {
                var buffer = new byte[32768];
                int size;
                while ((size = input.Read(buffer, 0, buffer.Length)) > 0)
                {
                    output.Write(buffer, 0, size);
                    output.Flush();
                }
            }
            catch (IOException) { }
            catch (ObjectDisposedException) { }
            finally
            {
                if (close) try { output.Close(); } catch (IOException) { }
            }
        });
        thread.IsBackground = true;
        thread.Start();
        return thread;
    }

    static int Start(string root, string[] argv)
    {
        if (!HasRequiredFiles(root))
            throw new IOException("A required local runtime file is missing.");
        bool headless = Automation(argv);
        if (headless && argv[0] == "--prepare-runtime")
            return 0;
        string python = Path.Combine(root, headless ? @"runtime\python.exe" : @"runtime\pythonw.exe");
        string entry = Path.Combine(root, headless ? @"app\warp_mcp.py" : @"app\studio.py");
        var args = new StringBuilder("-B -u " + Quote(entry));
        foreach (string item in argv)
        {
            string argument = item;
            if (!headless && !argument.StartsWith("--", StringComparison.Ordinal) &&
                (File.Exists(argument) || Directory.Exists(argument)))
                argument = Path.GetFullPath(argument);
            args.Append(" ").Append(Quote(argument));
        }
        var processInfo = new ProcessStartInfo(python, args.ToString()) { UseShellExecute = false,
                                                                          WorkingDirectory = root,
                                                                          CreateNoWindow = true };
        // Never inherit a different Qt installation or the developer's Python environment.
        foreach (string k in new string[] { "PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH",
                                            "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_PLATFORM",
                                            "QML2_IMPORT_PATH", "QT_STYLE_OVERRIDE" })
        {
            processInfo.EnvironmentVariables.Remove(k);
        }
        processInfo.EnvironmentVariables["WARP_HOME"] = Base.TrimEnd('\\');
        processInfo.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        processInfo.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
        processInfo.EnvironmentVariables["PYTHONUTF8"] = "1";
        processInfo.EnvironmentVariables["OPENBLAS_NUM_THREADS"] = "1";
        processInfo.EnvironmentVariables["OMP_NUM_THREADS"] = "1";
        if (headless)
        {
            processInfo.RedirectStandardInput = true;
            processInfo.RedirectStandardOutput = true;
            processInfo.RedirectStandardError = true;
            using (var child = Process.Start(processInfo))
            {
                if (child == null) throw new IOException("Could not start Warp automation.");
                var stdout = Pump(child.StandardOutput.BaseStream, Console.OpenStandardOutput(), false);
                var stderr = Pump(child.StandardError.BaseStream, Console.OpenStandardError(), false);
                if (argv[0] == "--mcp")
                    Pump(Console.OpenStandardInput(), child.StandardInput.BaseStream, true);
                else
                    child.StandardInput.Close();
                child.WaitForExit();
                stdout.Join();
                stderr.Join();
                return child.ExitCode;
            }
        }
        Progress("Opening the 3D workspace…", .95);
        using (Process process = Process.Start(processInfo))
        {
            if (process == null)
                throw new IOException("Could not start the local workspace.");
            var watch = Stopwatch.StartNew();
            while (!Silent && !process.WaitForExit(55) && watch.ElapsedMilliseconds < 15000)
            {
                process.Refresh();
                if (process.MainWindowHandle != IntPtr.Zero)
                    break;
                Application.DoEvents();
            }
            Hide();
            process.WaitForExit();
            return process.ExitCode;
        }
    }

    [STAThread]
    static int Main(string[] argv)
    {
        // Automated diagnostics must return an exit code without a splash or an error dialog.
        Silent = Automation(argv) || Array.IndexOf(argv, "--check") >= 0;
        CanInstall = !Silent || (argv.Length == 1 && argv[0] == "--prepare-runtime");
        try
        {
            if (!Silent)
            {
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                splash = new Welcome();
                splash.Show();
                Progress("Starting the workspace…", .02);
            }
#if BUNDLE
            string root = Expand();
#else
            string root = Base;
#endif
            return Start(root, argv);
        }
        catch (OperationCanceledException)
        {
            return 2;
        }
        catch (Exception e)
        {
            Hide();
            if (Automation(argv))
            {
                Console.Error.WriteLine("Warp startup failed. " + e.Message);
                return 1;
            }
            string message =
                "Warp could not start.\n\n" + e.Message +
                "\n\nKeep the executable in a writable folder with enough free space.";
            try
            {
                File.WriteAllText(Path.Combine(Base, "Launch error.txt"), e.ToString());
            }
            catch
            {
            }
            if (!Silent)
                MessageBox.Show(message, "Warp", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        finally
        {
            Hide();
        }
    }
}
