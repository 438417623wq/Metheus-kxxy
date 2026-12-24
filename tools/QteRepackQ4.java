import java.io.File;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/**
 * Multi-threaded offline Q8 (fmt=1) -> Q4 (fmt=2) repacker for MOSS QTE (Qwen3.5-9B).
 * Bit-exact layout parity with engine/src/kengine.c (deq_mat / quant_mat):
 *   - Per 1024-element tile b (32x32 HMX layout: e = 32*(r&~1) + 2*c + (r&1)):
 *     - Scale sc[b*32 + c] is per column c=0..31 (fp16), stored after all weights.
 *     - Q4 scale dh = fp16(mx / -8.f) where mx is the signed value with max |v| in column c.
 *     - Q4 nibble u = clamp((int)(v / dh + 8.5f), 0, 15).
 *     - Packed 512 bytes/tile: for k=0..3, i=0..127:
 *       dst[b*512 + k*128 + i] = (u[k*256 + i] & 0xF) | ((u[k*256 + 128 + i] & 0xF) << 4).
 */
public class QteRepackQ4 {
    static final int QD = 4096, QF = 12288, QL = 32, QIN_L = 12352, QIN_A = 10240;

    static long q8Bytes(long n) { return n + n / 16; }

    static byte[] repackMatrix(byte[] src, int off, long nLong) {
        final int n = (int) nLong;
        final int blocks = n / 1024;
        final int wOff = off;
        final int sOff = off + n;
        final int outWBytes = n / 2;
        final int outSBytes = blocks * 32 * 2;
        final byte[] out = new byte[outWBytes + outSBytes];
        final float[] col = new float[32];
        final int[] uTile = new int[1024];

        for (int b = 0; b < blocks; b++) {
            final int bwOff = wOff + b * 1024;
            final int bsOff = sOff + b * 64;
            final int outBsOff = outWBytes + b * 64;

            for (int c = 0; c < 32; c++) {
                final int si = bsOff + c * 2;
                final short sh8 = (short) ((src[si] & 0xFF) | ((src[si + 1] & 0xFF) << 8));
                final float sc8 = Float.float16ToFloat(sh8);

                float amax = 0f, mx = 0f;
                for (int r = 0; r < 32; r++) {
                    final int e = 32 * (r & ~1) + 2 * c + (r & 1);
                    final float v = sc8 * (float) src[bwOff + e];
                    col[r] = v;
                    final float av = Math.abs(v);
                    if (av > amax) { amax = av; mx = v; }
                }

                final short dhBits = Float.floatToFloat16(mx / -8.0f);
                final float dh = Float.float16ToFloat(dhBits);
                final float id = dh != 0.0f ? 1.0f / dh : 0.0f;

                final int osi = outBsOff + c * 2;
                out[osi] = (byte) (dhBits & 0xFF);
                out[osi + 1] = (byte) ((dhBits >>> 8) & 0xFF);

                for (int r = 0; r < 32; r++) {
                    final int e = 32 * (r & ~1) + 2 * c + (r & 1);
                    final float vf = col[r] * id + 8.5f;
                    int u = (int) vf;
                    if (u > 15) u = 15;
                    else if (u < 0) u = 0;
                    uTile[e] = u;
                }
            }

            final int outBwOff = b * 512;
            for (int k = 0; k < 4; k++) {
                final int dstK = outBwOff + k * 128;
                final int srcK = k * 256;
                for (int i = 0; i < 128; i++) {
                    out[dstK + i] = (byte) ((uTile[srcK + i] & 0x0F) | ((uTile[srcK + 128 + i] & 0x0F) << 4));
                }
            }
        }
        return out;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: java QteRepackQ4 <src_q8_dir> <dst_q4_dir>");
            System.exit(1);
        }
        final File srcDir = new File(args[0]);
        final File dstDir = new File(args[1]);
        dstDir.mkdirs();

        for (String name : new String[]{"qte.json", "qte_emb.bf16", "qte_norm.f32"}) {
            File sf = new File(srcDir, name);
            if (sf.isFile()) {
                File df = new File(dstDir, name);
                if (!df.isFile() || df.length() != sf.length()) {
                    Files.copy(sf.toPath(), df.toPath(), StandardCopyOption.REPLACE_EXISTING);
                }
            }
        }
        Files.writeString(new File(dstDir, "format.txt").toPath(), "q4\n", StandardCharsets.US_ASCII);

        int threads = Math.min(4, Runtime.getRuntime().availableProcessors());
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        long t0 = System.currentTimeMillis();
        for (int i = 0; i < QL; i++) {
            final int layer = i;
            pool.submit(() -> {
                try {
                    File sf32 = new File(srcDir, "qte_l" + layer + ".f32");
                    File df32 = new File(dstDir, "qte_l" + layer + ".f32");
                    Files.copy(sf32.toPath(), df32.toPath(), StandardCopyOption.REPLACE_EXISTING);

                    boolean lin = ((layer + 1) % 4) != 0;
                    long nin = lin ? QIN_L : QIN_A;
                    long qf4 = (long) QD * (QF / 4);
                    // kblock_imp.c:2713-2717: when (QF/4) % KC == 0 (3072 % 512 == 0), down^T is stored as 4 independent quarters!
                    long[] mats = new long[]{(long) QD * nin, (long) QD * QD, (long) QD * QF, (long) QD * QF, qf4, qf4, qf4, qf4};
                    byte[] raw = Files.readAllBytes(new File(srcDir, "qte_l" + layer + ".w").toPath());
                    int off = 0;
                    File outF = new File(dstDir, "qte_l" + layer + ".w");
                    try (FileOutputStream fos = new FileOutputStream(outF)) {
                        for (long n : mats) {
                            byte[] packed = repackMatrix(raw, off, n);
                            fos.write(packed);
                            off += (int) q8Bytes(n);
                        }
                    }
                    if (off != raw.length) {
                        throw new IllegalStateException("Layer " + layer + " size mismatch: " + off + " vs " + raw.length);
                    }
                    System.out.printf("layer %2d/%d OK (%.1f MiB)%n", layer + 1, QL, outF.length() / (1024.0 * 1024.0));
                } catch (Exception e) {
                    e.printStackTrace();
                    System.exit(2);
                }
            });
        }
        pool.shutdown();
        if (!pool.awaitTermination(30, TimeUnit.MINUTES)) {
            throw new RuntimeException("Timed out");
        }
        System.out.printf("DONE in %.1fs -> %s%n", (System.currentTimeMillis() - t0) / 1000.0, dstDir.getAbsolutePath());
    }
}
