/*
 * BacklineGen frequency analysis - plain C, built with `clang -O3 -shared -fPIC freq.c -lm`.
 *
 * Works on mono float32 audio. All spectra are magnitude spectra of a Hann-windowed,
 * power-averaged STFT with fft_size/2+1 bins (bin k = k * sr / fft_size Hz).
 *
 *   bg_avg_spectrum      averaged magnitude spectrum of a signal
 *   bg_spectral_features centroid, 85% rolloff, flatness, total energy
 *   bg_band_energy       energy per frequency band (dB)
 *   bg_peaks             spectral peaks with parabolic interpolation (Hz, dB)
 *   bg_tuning            tuning offset in cents vs A440 equal temperament
 *   bg_chroma            12-bin pitch-class profile (C = 0), tuning-corrected
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int bg_version(void) { return 1; }

static int is_pow2(int n) { return n > 1 && (n & (n - 1)) == 0; }

/* In-place iterative radix-2 FFT with a precomputed twiddle table (cos/sin of 2*pi*k/n). */
static void fft(double *re, double *im, int n, const double *tw_re, const double *tw_im) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; k++) {
                double wr = tw_re[k * step], wi = tw_im[k * step];
                int a = i + k, b = a + half;
                double xr = re[b] * wr - im[b] * wi;
                double xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr;        im[a] += xi;
            }
        }
    }
}

/* Averaged magnitude spectrum. Frames start every `hop` samples; the last partial frame is
 * zero-padded. Returns the number of frames, or -1 for invalid arguments / allocation failure. */
int bg_avg_spectrum(const float *x, int n, int fft_size, int hop, double *mag_out) {
    if (!x || !mag_out || n <= 0 || !is_pow2(fft_size) || hop <= 0) return -1;
    int nb = fft_size / 2 + 1;
    double *re = malloc(sizeof(double) * fft_size), *im = malloc(sizeof(double) * fft_size);
    double *win = malloc(sizeof(double) * fft_size);
    double *tw_re = malloc(sizeof(double) * (fft_size / 2)), *tw_im = malloc(sizeof(double) * (fft_size / 2));
    double *acc = calloc(nb, sizeof(double));
    if (!re || !im || !win || !tw_re || !tw_im || !acc) {
        free(re); free(im); free(win); free(tw_re); free(tw_im); free(acc);
        return -1;
    }
    double wsum = 0.0;
    for (int i = 0; i < fft_size; i++) {
        win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * i / fft_size);
        wsum += win[i];
    }
    for (int k = 0; k < fft_size / 2; k++) {
        tw_re[k] = cos(-2.0 * M_PI * k / fft_size);
        tw_im[k] = sin(-2.0 * M_PI * k / fft_size);
    }
    int frames = 0;
    for (int start = 0; start < n || frames == 0; start += hop) {
        for (int i = 0; i < fft_size; i++) {
            int s = start + i;
            re[i] = (s < n ? (double)x[s] : 0.0) * win[i];
            im[i] = 0.0;
        }
        fft(re, im, fft_size, tw_re, tw_im);
        for (int k = 0; k < nb; k++) acc[k] += re[k] * re[k] + im[k] * im[k];
        frames++;
        if (start + fft_size >= n) break;
    }
    double scale = 2.0 / wsum;  /* sine of amplitude A -> peak magnitude ~A */
    for (int k = 0; k < nb; k++) mag_out[k] = sqrt(acc[k] / frames) * scale;
    free(re); free(im); free(win); free(tw_re); free(tw_im); free(acc);
    return frames;
}

/* out[0] centroid (Hz), out[1] 85% rolloff (Hz), out[2] flatness (0..1), out[3] total energy. */
void bg_spectral_features(const double *mag, int nbins, double sr, int fft_size, double *out) {
    double e = 0.0, num = 0.0, logsum = 0.0;
    int used = 0;
    for (int k = 1; k < nbins; k++) {
        double p = mag[k] * mag[k], f = k * sr / fft_size;
        e += p; num += f * p;
        logsum += log(p + 1e-20); used++;
    }
    out[0] = e > 0 ? num / e : 0.0;
    double target = 0.85 * e, c = 0.0;
    out[1] = 0.0;
    for (int k = 1; k < nbins; k++) {
        c += mag[k] * mag[k];
        if (c >= target) { out[1] = k * sr / fft_size; break; }
    }
    double am = used ? e / used : 0.0, gm = used ? exp(logsum / used) : 0.0;
    out[2] = am > 0 ? gm / am : 0.0;
    out[3] = e;
}

/* Energy per band [edges[i], edges[i+1]) in dB (relative to full scale sine = 0 dB-ish). */
void bg_band_energy(const double *mag, int nbins, double sr, int fft_size,
                    const double *edges, int n_bands, double *out_db) {
    for (int b = 0; b < n_bands; b++) {
        double e = 0.0;
        for (int k = 1; k < nbins; k++) {
            double f = k * sr / fft_size;
            if (f >= edges[b] && f < edges[b + 1]) e += mag[k] * mag[k];
        }
        out_db[b] = 10.0 * log10(e + 1e-20);
    }
}

/* Local maxima between fmin and fmax, at most `max_peaks`, louder than (loudest - rel_db).
 * Frequencies refined by parabolic interpolation on the dB spectrum. Sorted loudest first. */
int bg_peaks(const double *mag, int nbins, double sr, int fft_size, double fmin, double fmax,
             int max_peaks, double rel_db, double *freqs, double *mags_db) {
    if (max_peaks <= 0) return 0;
    double top = -1e30;
    int k0 = (int)ceil(fmin * fft_size / sr), k1 = (int)floor(fmax * fft_size / sr);
    if (k0 < 1) k0 = 1;
    if (k1 > nbins - 2) k1 = nbins - 2;
    for (int k = k0; k <= k1; k++) {
        double d = 20.0 * log10(mag[k] + 1e-20);
        if (d > top) top = d;
    }
    int count = 0;
    for (int k = k0; k <= k1; k++) {
        if (!(mag[k] > mag[k - 1] && mag[k] >= mag[k + 1])) continue;
        double a = 20.0 * log10(mag[k - 1] + 1e-20), b = 20.0 * log10(mag[k] + 1e-20),
               c = 20.0 * log10(mag[k + 1] + 1e-20);
        if (b < top - rel_db) continue;
        double denom = a - 2.0 * b + c, p = denom != 0.0 ? 0.5 * (a - c) / denom : 0.0;
        double f = (k + p) * sr / fft_size, db = b - 0.25 * (a - c) * p;
        /* insert into the sorted (loudest first) list */
        int pos = count < max_peaks ? count : max_peaks - 1;
        if (count == max_peaks && db <= mags_db[pos]) continue;
        while (pos > 0 && mags_db[pos - 1] < db) {
            freqs[pos] = freqs[pos - 1]; mags_db[pos] = mags_db[pos - 1]; pos--;
        }
        freqs[pos] = f; mags_db[pos] = db;
        if (count < max_peaks) count++;
    }
    return count;
}

/* Tuning offset in cents (-50..50) relative to A440 equal temperament: circular mean of the
 * peaks' deviations from the nearest semitone, weighted by linear magnitude. */
double bg_tuning(const double *freqs, const double *mags_db, int n) {
    double sx = 0.0, sy = 0.0;
    for (int i = 0; i < n; i++) {
        if (freqs[i] <= 0) continue;
        double semis = 12.0 * log2(freqs[i] / 440.0);
        double dev = semis - floor(semis + 0.5);           /* -0.5..0.5 semitone */
        double w = pow(10.0, mags_db[i] / 20.0);
        sx += w * cos(2.0 * M_PI * dev);
        sy += w * sin(2.0 * M_PI * dev);
    }
    if (sx == 0.0 && sy == 0.0) return 0.0;
    return 100.0 * atan2(sy, sx) / (2.0 * M_PI);
}

/* Pitch-class energy (C=0 ... B=11) of bins between fmin and fmax, after removing the tuning
 * offset; each bin goes to its nearest semitone. Amplitude scale, strongest class = 1. */
void bg_chroma(const double *mag, int nbins, double sr, int fft_size, double fmin, double fmax,
               double tuning_cents, double *chroma) {
    for (int i = 0; i < 12; i++) chroma[i] = 0.0;
    for (int k = 1; k < nbins; k++) {
        double f = k * sr / fft_size;
        if (f < fmin || f > fmax) continue;
        double midi = 69.0 + 12.0 * log2(f / 440.0) - tuning_cents / 100.0;
        int pc = ((int)floor(midi + 0.5) % 12 + 12) % 12;
        chroma[pc] += mag[k] * mag[k];
    }
    double mx = 0.0;
    for (int i = 0; i < 12; i++) {
        chroma[i] = sqrt(chroma[i]);  /* amplitude scale: a doubled root does not hide the third */
        if (chroma[i] > mx) mx = chroma[i];
    }
    if (mx > 0) for (int i = 0; i < 12; i++) chroma[i] /= mx;
}
