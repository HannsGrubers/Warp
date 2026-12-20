// Fixed-intrinsic bundle adjustment kernels. The parent owns the mapped buffers,
// manifold updates, line search, stopping schedule and final similarity gauge.
using System;
using System.Globalization;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Threading;
using System.Threading.Tasks;

internal sealed unsafe class PoseWorker
{
    private readonly int cameraCount, landmarkCount, observationCount, partitionCount;
    private readonly bool angular;
    private readonly ParallelOptions parallel;
    private double focalLength, principalX, principalY, squaredCutoff, damping;

    // Double arrays appear first. Interchange layouts are documented in core.py.
    private double *centers, rotations, points, measurements, squaredErrors, schurMatrix, cameraRhs,
        pointSteps;
    private int *track, view, trackStarts, cameraOrder, cameraStarts;
    // Private pinned scratch buffers. No pointer escapes the Run scope.
    private double *cameraPartials, crossBlocks, pointData, rowBuffers;
    private double[] cpuCamera, cpuCross, cpuPoints, cpuRows;

    private PoseWorker(int cameras, int landmarks, int observations, bool isAngular, int threads)
    {
        cameraCount = cameras;
        landmarkCount = landmarks;
        observationCount = observations;
        angular = isAngular;
        if (cameraCount < 1 || cameraCount > 3000 || landmarkCount < 1 ||
            observationCount < landmarkCount || observationCount > 20000000 || threads < 1 ||
            threads > 64)
            throw new ArgumentException("Invalid problem dimensions or worker count");
        partitionCount = Math.Min(32, landmarkCount);
        parallel = new ParallelOptions { MaxDegreeOfParallelism = threads };
        int workers, io;
        ThreadPool.GetMinThreads(out workers, out io);
        ThreadPool.SetMinThreads(Math.Max(threads, workers), io);
        cpuCamera = new double[checked(partitionCount * cameraCount * 48)];
        cpuCross = new double[checked(observationCount * 18)];
        cpuPoints = new double[checked(landmarkCount * 12)];
        cpuRows = new double[checked(partitionCount * cameraCount * 36)];
    }

    // This order must match _Channel.__init__ in core.py exactly. All doubles
    // precede the int32 index arrays. Offsets are in elements of the pointer type.
    private void Bind(byte* raw, long bytes)
    {
        long doubles = 3L + 12L * cameraCount + 6L * landmarkCount + 4L * observationCount +
                       36L * cameraCount * cameraCount + 6L * cameraCount;
        long ints = 3L * observationCount + landmarkCount + cameraCount + 2;
        if (bytes != 8 * doubles + 4 * ints)
            throw new InvalidDataException("Map length mismatch");
        double* start = (double*)raw;
        focalLength = start[0];
        principalX = start[1];
        principalY = start[2];
        centers = start + 3;
        rotations = centers + 3 * cameraCount;
        points = rotations + 9 * cameraCount;
        measurements = points + 3 * landmarkCount;
        squaredErrors = measurements + 3 * observationCount;
        schurMatrix = squaredErrors + observationCount;
        cameraRhs = schurMatrix + 36 * cameraCount * cameraCount;
        pointSteps = cameraRhs + 6 * cameraCount;
        track = (int*)(pointSteps + 3 * landmarkCount);
        view = track + observationCount;
        trackStarts = view + observationCount;
        cameraOrder = trackStarts + landmarkCount + 1;
        cameraStarts = cameraOrder + observationCount;
        if (trackStarts[0] != 0 || trackStarts[landmarkCount] != observationCount ||
            cameraStarts[0] != 0 || cameraStarts[cameraCount] != observationCount)
            throw new InvalidDataException("Invalid outer offsets");
        for (int i = 0; i < landmarkCount; i++)
        {
            if (trackStarts[i] < 0 || trackStarts[i] >= trackStarts[i + 1] ||
                trackStarts[i + 1] > observationCount)
                throw new InvalidDataException("Empty point or invalid offset");
            for (int j = trackStarts[i]; j < trackStarts[i + 1]; j++)
                if (track[j] != i || view[j] < 0 || view[j] >= cameraCount)
                    throw new InvalidDataException("Point or camera index out of range");
        }
        for (int i = 0; i < cameraCount; i++)
        {
            if (cameraStarts[i] < 0 || cameraStarts[i + 1] - cameraStarts[i] < 8 ||
                cameraStarts[i + 1] > observationCount)
                throw new InvalidDataException("Insufficient observation coverage");
            for (int j = cameraStarts[i]; j < cameraStarts[i + 1]; j++)
                if (cameraOrder[j] < 0 || cameraOrder[j] >= observationCount ||
                    view[cameraOrder[j]] != i)
                    throw new InvalidDataException("Invalid camera order");
        }
    }

    // Replace a symmetric positive 3x3 point normal by its inverse via LDL^T.
    private static void InvertPoint(double* V, double damp)
    {
        double a = V[0] + damp * Math.Max(1e-8, V[0]);
        double b = V[4] + damp * Math.Max(1e-8, V[4]);
        double c = V[8] + damp * Math.Max(1e-8, V[8]);
        double u = V[3] / a;
        double v = V[6] / a;
        double d = b - u * V[3];
        double h = V[7] - v * V[3];
        double w = h / d;
        double k = c - v * V[6] - w * h;
        if (!(a > 0 && d > 0 && k > 0))
            throw new ArithmeticException("Indefinite point block");
        double x = u * w - v, ik = 1.0 / k, id = 1.0 / d;
        V[0] = 1.0 / a + u * u * id + x * x * ik;
        V[1] = V[3] = -u * id - x * w * ik;
        V[2] = V[6] = x * ik;
        V[4] = id + w * w * ik;
        V[5] = V[7] = -w * ik;
        V[8] = ik;
    }

    // Work ranges never split tracks. Each range owns a small camera accumulator.
    // Jacobian columns are rotation and point, each represented by three values.
    // The translation derivative is exactly the negative point derivative.
    private void Normals(int part)
    {
        double* jacobian = stackalloc double[18];
        double* partitionBase = cameraPartials + part * cameraCount * 48;
        int finish = (int)((long)landmarkCount * (part + 1) / partitionCount);
        for (int id = (int)((long)landmarkCount * part / partitionCount); id < finish; id++)
        {
            // The first nine entries hold the normal block, followed by its three-vector gradient.
            double* pointBlock = pointData + 12 * id;
            for (int j = 0; j < 12; j++)
                pointBlock[j] = 0;
            double* point = points + 3 * id;
            for (int row = trackStarts[id]; row < trackStarts[id + 1]; row++)
            {
                int cameraIndex = view[row];
                double* center = centers + 3 * cameraIndex;
                double* rotation = rotations + 9 * cameraIndex;
                double* observed = measurements + 3 * row;
                double dx = point[0] - center[0], dy = point[1] - center[1],
                       dz = point[2] - center[2];
                double camX = rotation[0] * dx + rotation[1] * dy + rotation[2] * dz;
                double camY = rotation[3] * dx + rotation[4] * dy + rotation[5] * dz;
                double camZ = rotation[6] * dx + rotation[7] * dy + rotation[8] * dz;
                double ex, ey, ez;
                if (angular)
                {
                    double d = Math.Max(Math.Sqrt(camX * camX + camY * camY + camZ * camZ), 1e-12);
                    camX /= d;
                    camY /= d;
                    camZ /= d;
                    ex = (camX - observed[0]) * focalLength;
                    ey = (camY - observed[1]) * focalLength;
                    ez = (camZ - observed[2]) * focalLength;
                    jacobian[0] = 0;
                    jacobian[1] = -camZ * focalLength;
                    jacobian[2] = camY * focalLength;
                    jacobian[3] = camZ * focalLength;
                    jacobian[4] = 0;
                    jacobian[5] = -camX * focalLength;
                    jacobian[6] = -camY * focalLength;
                    jacobian[7] = camX * focalLength;
                    jacobian[8] = 0;
                    double q = focalLength / d;
                    double aa = (1.0 - camX * camX) * q, ab = -camX * camY * q,
                           ac = -camX * camZ * q;
                    double bb = (1.0 - camY * camY) * q, bc = -camY * camZ * q,
                           cc = (1.0 - camZ * camZ) * q;
                    for (int t = 0; t < 3; t++)
                    {
                        jacobian[9 + 3 * t] =
                            aa * rotation[t] + ab * rotation[3 + t] + ac * rotation[6 + t];
                        jacobian[10 + 3 * t] =
                            ab * rotation[t] + bb * rotation[3 + t] + bc * rotation[6 + t];
                        jacobian[11 + 3 * t] =
                            ac * rotation[t] + bc * rotation[3 + t] + cc * rotation[6 + t];
                    }
                }
                else
                {
                    if (camZ <= 0)
                        throw new ArithmeticException("Invalid depth during polish");
                    double nx = camX / camZ, ny = camY / camZ, q = focalLength / camZ, rx = -nx * q,
                           ry = -ny * q;
                    ex = focalLength * nx + principalX - observed[0];
                    ey = focalLength * ny + principalY - observed[1];
                    ez = 0;
                    jacobian[0] = rx * camY;
                    jacobian[1] = -q * camZ + ry * camY;
                    jacobian[2] = 0;
                    jacobian[3] = q * camZ - rx * camX;
                    jacobian[4] = -ry * camX;
                    jacobian[5] = 0;
                    jacobian[6] = -q * camY;
                    jacobian[7] = q * camX;
                    jacobian[8] = 0;
                    for (int t = 0; t < 3; t++)
                    {
                        jacobian[9 + 3 * t] = q * rotation[t] + rx * rotation[6 + t];
                        jacobian[10 + 3 * t] = q * rotation[3 + t] + ry * rotation[6 + t];
                        jacobian[11 + 3 * t] = 0;
                    }
                }
                double errorSquared = ex * ex + ey * ey + ez * ez;
                squaredErrors[row] = errorSquared;
                double weight = 1.0 / (1.0 + errorSquared / squaredCutoff);
                // 36 Hessian entries and six gradient entries occupy a padded 48-double row.
                double* cameraBlock = partitionBase + cameraIndex * 48;
                double* coupling = crossBlocks + 18 * row;
                for (int column = 0; column < 6; column++)
                {
                    double x0 = jacobian[3 * column] * weight,
                           x1 = jacobian[3 * column + 1] * weight,
                           x2 = jacobian[3 * column + 2] * weight;
                    double gradient = x0 * ex + x1 * ey + x2 * ez;
                    double u = x0 * jacobian[9] + x1 * jacobian[10] + x2 * jacobian[11];
                    double v = x0 * jacobian[12] + x1 * jacobian[13] + x2 * jacobian[14];
                    double w = x0 * jacobian[15] + x1 * jacobian[16] + x2 * jacobian[17];
                    if (column < 3)
                    {
                        cameraBlock[36 + column] += gradient;
                        cameraBlock[6 * column] +=
                            x0 * jacobian[0] + x1 * jacobian[1] + x2 * jacobian[2];
                        cameraBlock[6 * column + 1] +=
                            x0 * jacobian[3] + x1 * jacobian[4] + x2 * jacobian[5];
                        cameraBlock[6 * column + 2] +=
                            x0 * jacobian[6] + x1 * jacobian[7] + x2 * jacobian[8];
                    }
                    else
                    {
                        pointBlock[6 + column] += gradient;
                        cameraBlock[36 + column] -= gradient;
                        pointBlock[3 * column - 9] += u;
                        pointBlock[3 * column - 8] += v;
                        pointBlock[3 * column - 7] += w;
                        u = -u;
                        v = -v;
                        w = -w;
                    }
                    coupling[3 * column] = u;
                    coupling[3 * column + 1] = v;
                    coupling[3 * column + 2] = w;
                    cameraBlock[6 * column + 3] -= u;
                    cameraBlock[6 * column + 4] -= v;
                    cameraBlock[6 * column + 5] -= w;
                }
            }
            InvertPoint(pointBlock, damping);
        }
    }

    // One writer for each camera row, no atomics. Assemble in contiguous 6x6
    // blocks, then scatter the upper triangle into SciPy's column-major buffer.
    // Each camera pair sharing a point contributes -B_i V^-1 B_j^T.
    // The diagonal already contains the direct camera term and damping.
    private void Schur(int part)
    {
        double* elimination = stackalloc double[18];
        double* diagonal = stackalloc double[42];
        int width = 6 * cameraCount;
        int scratch = part * cameraCount * 36;
        double* blocks = rowBuffers + scratch;
        for (int i = part; i < cameraCount; i += partitionCount)
        {
            Array.Clear(cpuRows, scratch + 36 * i, 36 * (cameraCount - i));
            for (int k = 0; k < 42; k++)
                diagonal[k] = 0;
            for (int chunk = 0; chunk < partitionCount; chunk++)
            {
                double* input = cameraPartials + (chunk * cameraCount + i) * 48;
                for (int k = 0; k < 42; k++)
                    diagonal[k] += input[k];
            }
            for (int k = 0; k < 6; k++)
                diagonal[7 * k] += damping * Math.Max(1e-8, diagonal[7 * k]);
            double* rowRhs = cameraRhs + i * 6;
            for (int k = 0; k < 6; k++)
                rowRhs[k] = -diagonal[36 + k];
            for (int a = cameraStarts[i]; a < cameraStarts[i + 1]; a++)
            {
                int k = cameraOrder[a], id = track[k];
                double* coupling =
                    crossBlocks +
                    18 *
                        k; // The first nine entries hold the normal block, followed by its three-vector gradient.
                double* pointBlock = pointData + 12 * id;
                for (int h = 0; h < 6; h++)
                {
                    double p = coupling[h * 3], q = coupling[h * 3 + 1], r = coupling[h * 3 + 2];
                    double g0 = p * pointBlock[0] + q * pointBlock[3] + r * pointBlock[6];
                    double g1 = p * pointBlock[1] + q * pointBlock[4] + r * pointBlock[7];
                    double g2 = p * pointBlock[2] + q * pointBlock[5] + r * pointBlock[8];
                    elimination[h * 3] = g0;
                    elimination[h * 3 + 1] = g1;
                    elimination[h * 3 + 2] = g2;
                    rowRhs[h] += g0 * pointBlock[9] + g1 * pointBlock[10] + g2 * pointBlock[11];
                }
                for (int otherRow = trackStarts[id]; otherRow < trackStarts[id + 1]; otherRow++)
                {
                    int j = view[otherRow];
                    if (j < i)
                        continue;
                    double* block = blocks + 36 * j;
                    double* otherCoupling = crossBlocks + 18 * otherRow;
                    for (int h = 0; h < 6; h++, block += 6)
                    {
                        double a0 = elimination[h * 3], a1 = elimination[h * 3 + 1],
                               a2 = elimination[h * 3 + 2];
                        block[0] -=
                            a0 * otherCoupling[0] + a1 * otherCoupling[1] + a2 * otherCoupling[2];
                        block[1] -=
                            a0 * otherCoupling[3] + a1 * otherCoupling[4] + a2 * otherCoupling[5];
                        block[2] -=
                            a0 * otherCoupling[6] + a1 * otherCoupling[7] + a2 * otherCoupling[8];
                        block[3] -=
                            a0 * otherCoupling[9] + a1 * otherCoupling[10] + a2 * otherCoupling[11];
                        block[4] -= a0 * otherCoupling[12] + a1 * otherCoupling[13] +
                                    a2 * otherCoupling[14];
                        block[5] -= a0 * otherCoupling[15] + a1 * otherCoupling[16] +
                                    a2 * otherCoupling[17];
                    }
                }
            }
            for (int k = 0; k < 36; k++)
                blocks[36 * i + k] += diagonal[k];
            for (int j = i; j < cameraCount; j++)
            {
                double* src = blocks + 36 * j;
                for (int h = 0; h < 6; h++)
                {
                    double* dest = schurMatrix + (6 * j + h) * width + 6 * i;
                    for (int k = 0; k < 6; k++)
                        dest[k] = src[6 * k + h];
                }
            }
        }
    }

    // Python has solved the reduced system in place. cameraRhs now holds
    // camera increments. Recover each point increment using its cached inverse.
    private void BackSubstitute(int part)
    {
        int finish = (int)((long)landmarkCount * (part + 1) / partitionCount);
        for (int j = (int)((long)landmarkCount * part / partitionCount); j < finish; j++)
        {
            double* pointBlock = pointData + j * 12;
            double x = pointBlock[9], y = pointBlock[10], z = pointBlock[11];
            for (int k = trackStarts[j]; k < trackStarts[j + 1]; k++)
            {
                double* step = cameraRhs + 6 * view[k];
                double* coupling = crossBlocks + 18 * k;
                for (int a = 0; a < 6; a++, coupling += 3)
                {
                    x += coupling[0] * step[a];
                    y += coupling[1] * step[a];
                    z += coupling[2] * step[a];
                }
            }
            pointSteps[j * 3] = -(pointBlock[0] * x + pointBlock[1] * y + pointBlock[2] * z);
            pointSteps[j * 3 + 1] = -(pointBlock[3] * x + pointBlock[4] * y + pointBlock[5] * z);
            pointSteps[j * 3 + 2] = -(pointBlock[6] * x + pointBlock[7] * y + pointBlock[8] * z);
        }
    }

    // A line search can reject a trial without rebuilding any normal blocks.
    private void Errors(int part)
    {
        int finish = (int)((long)observationCount * (part + 1) / partitionCount);
        for (int row = (int)((long)observationCount * part / partitionCount); row < finish; row++)
        {
            int cameraIndex = view[row];
            double* point = points + 3 * track[row];
            double* center = centers + 3 * cameraIndex;
            double* rotation = rotations + 9 * cameraIndex;
            double* observed = measurements + 3 * row;
            double dx = point[0] - center[0], dy = point[1] - center[1], dz = point[2] - center[2];
            double camX = rotation[0] * dx + rotation[1] * dy + rotation[2] * dz;
            double camY = rotation[3] * dx + rotation[4] * dy + rotation[5] * dz;
            double camZ = rotation[6] * dx + rotation[7] * dy + rotation[8] * dz;
            double ex, ey, ez;
            if (angular)
            {
                double d = Math.Max(Math.Sqrt(camX * camX + camY * camY + camZ * camZ), 1e-12);
                ex = (camX / d - observed[0]) * focalLength;
                ey = (camY / d - observed[1]) * focalLength;
                ez = (camZ / d - observed[2]) * focalLength;
            }
            else
            {
                if (camZ <= 0)
                {
                    squaredErrors[row] = double.PositiveInfinity;
                    continue;
                }
                ex = focalLength * (camX / camZ) + principalX - observed[0];
                ey = focalLength * (camY / camZ) + principalY - observed[1];
                ez = 0;
            }
            squaredErrors[row] = ex * ex + ey * ey + ez * ez;
        }
    }

    // One flushed acknowledgement per command transfers ownership of the map.
    // Keep stdout exclusively for this protocol.
    private static void Reply()
    {
        Console.WriteLine("OK");
        Console.Out.Flush();
    }

    private void Run(byte* data, long bytes)
    {
        Bind(data, bytes);
        fixed(double* pinnedCamera = cpuCamera, pinnedCross = cpuCross, pinnedPoints = cpuPoints,
              pinnedRows = cpuRows)
        {
            cameraPartials = pinnedCamera;
            crossBlocks = pinnedCross;
            pointData = pinnedPoints;
            rowBuffers = pinnedRows;
            Reply();
            string command;
            while ((command = Console.ReadLine()) != null && command != "EXIT")
            {
                if (command == "BACK")
                    Parallel.For(0, partitionCount, parallel, BackSubstitute);
                else if (command == "ERROR")
                    Parallel.For(0, partitionCount, parallel, Errors);
                else if (command.StartsWith("NORMAL "))
                {
                    string[] arguments = command.Split(' ');
                    squaredCutoff = Double.Parse(arguments[1], CultureInfo.InvariantCulture);
                    damping = Double.Parse(arguments[2], CultureInfo.InvariantCulture);
                    if (!(squaredCutoff > 0 && damping > 0))
                        throw new ArgumentException("Invalid cutoff or damping");
                    Array.Clear(cpuCamera, 0, cpuCamera.Length);
                    Parallel.For(0, partitionCount, parallel, Normals);
                    Parallel.For(0, partitionCount, parallel, Schur);
                }
                else
                    throw new ArgumentException("Unknown command");
                Reply();
            }
        }
    }

    public static int Main(string[] args)
    {
        try
        {
            if (args.Length != 7)
                throw new ArgumentException(
                    "Expected shared memory, byte count, dimensions, mode and threads");
            long bytes = Int64.Parse(args[1]);
            PoseWorker job =
                new PoseWorker(Int32.Parse(args[2]), Int32.Parse(args[3]), Int32.Parse(args[4]),
                               args[5] == "angular", Int32.Parse(args[6]));
            using (var map = MemoryMappedFile.OpenExisting(
                       args[0], MemoryMappedFileRights
                                    .ReadWrite)) using (var accessor =
                                                            map.CreateViewAccessor(
                                                                0, bytes,
                                                                MemoryMappedFileAccess.ReadWrite))
            {
                byte* raw = null;
                accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref raw);
                try
                {
                    job.Run(raw, bytes);
                }
                finally
                {
                    accessor.SafeMemoryMappedViewHandle.ReleasePointer();
                }
            }
            return 0;
        }
        catch (Exception ex)
        {
            Console.WriteLine("ERROR " + ex.GetBaseException().Message);
            Console.Out.Flush();
            return 1;
        }
    }
}
