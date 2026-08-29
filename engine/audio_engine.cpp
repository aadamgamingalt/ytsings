#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <sndfile.h>
#include <rubberband/RubberBandStretcher.h>
#include <lame/lame.h>

// Read a WAV/FLAC file into float samples
bool readAudio(const std::string& path, std::vector<float>& samples, int& sampleRate, int& channels) {
    SF_INFO info{};
    SNDFILE* f = sf_open(path.c_str(), SFM_READ, &info);
    if (!f) { std::cerr << "Cannot open: " << path << "
"; return false; }
    sampleRate = info.samplerate;
    channels   = info.channels;
    samples.resize(info.frames * info.channels);
    sf_readf_float(f, samples.data(), info.frames);
    sf_close(f);
    return true;
}

// Write float samples to WAV
bool writeAudio(const std::string& path, const std::vector<float>& samples, int sampleRate, int channels) {
    SF_INFO info{};
    info.samplerate = sampleRate;
    info.channels   = channels;
    info.format     = SF_FORMAT_WAV | SF_FORMAT_FLOAT;
    SNDFILE* f = sf_open(path.c_str(), SFM_WRITE, &info);
    if (!f) { std::cerr << "Cannot write: " << path << "
"; return false; }
    sf_writef_float(f, samples.data(), samples.size() / channels);
    sf_close(f);
    return true;
}

// Pitch shift in semitones using RubberBand, no tempo change
std::vector<float> pitchShift(const std::vector<float>& input, int sampleRate, int channels, double semitones) {
    using namespace RubberBand;
    RubberBandStretcher stretcher(sampleRate, channels,
        RubberBandStretcher::OptionProcessOffline |
        RubberBandStretcher::OptionPitchHighQuality |
        RubberBandStretcher::OptionFormantPreserved); // prevents chipmunk effect
    stretcher.setPitchScale(std::pow(2.0, semitones / 12.0));
    stretcher.setTimeRatio(1.0); // no tempo change

    size_t frames = input.size() / channels;
    // De-interleave
    std::vector<std::vector<float>> deint(channels, std::vector<float>(frames));
    for (size_t i = 0; i < frames; i++)
        for (int c = 0; c < channels; c++)
            deint[c][i] = input[i * channels + c];

    std::vector<const float*> ptrs(channels);
    for (int c = 0; c < channels; c++) ptrs[c] = deint[c].data();

    stretcher.study(ptrs.data(), frames, true);
    stretcher.process(ptrs.data(), frames, true);

    std::vector<float> output;
    std::vector<std::vector<float>> outBuf(channels, std::vector<float>(frames + 8192));
    std::vector<float*> outPtrs(channels);
    for (int c = 0; c < channels; c++) outPtrs[c] = outBuf[c].data();

    size_t retrieved = 0;
    while (true) {
        int avail = stretcher.available();
        if (avail <= 0) break;
        size_t got = stretcher.retrieve(outPtrs.data(), avail);
        for (size_t i = 0; i < got; i++)
            for (int c = 0; c < channels; c++)
                output.push_back(outBuf[c][i]);
        retrieved += got;
    }
    return output;
}

// Time stretch to target duration (seconds) using RubberBand
std::vector<float> timeStretch(const std::vector<float>& input, int sampleRate, int channels, double targetDurationSec) {
    using namespace RubberBand;
    double inputDuration = (double)(input.size() / channels) / sampleRate;
    double ratio = targetDurationSec / inputDuration;
    if (ratio <= 0.0) ratio = 1.0;

    RubberBandStretcher stretcher(sampleRate, channels,
        RubberBandStretcher::OptionProcessOffline |
        RubberBandStretcher::OptionPitchHighQuality |
        RubberBandStretcher::OptionFormantPreserved);
    stretcher.setTimeRatio(ratio);
    stretcher.setPitchScale(1.0);

    size_t frames = input.size() / channels;
    std::vector<std::vector<float>> deint(channels, std::vector<float>(frames));
    for (size_t i = 0; i < frames; i++)
        for (int c = 0; c < channels; c++)
            deint[c][i] = input[i * channels + c];

    std::vector<const float*> ptrs(channels);
    for (int c = 0; c < channels; c++) ptrs[c] = deint[c].data();

    stretcher.study(ptrs.data(), frames, true);
    stretcher.process(ptrs.data(), frames, true);

    std::vector<float> output;
    std::vector<std::vector<float>> outBuf(channels, std::vector<float>(frames * 4));
    std::vector<float*> outPtrs(channels);
    for (int c = 0; c < channels; c++) outPtrs[c] = outBuf[c].data();

    while (true) {
        int avail = stretcher.available();
        if (avail <= 0) break;
        size_t got = stretcher.retrieve(outPtrs.data(), avail);
        for (size_t i = 0; i < got; i++)
            for (int c = 0; c < channels; c++)
                output.push_back(outBuf[c][i]);
    }
    return output;
}

// Export final assembled samples to MP3 at 320kbps
bool exportMp3(const std::string& path, const std::vector<float>& samples, int sampleRate, int channels) {
    lame_t lame = lame_init();
    lame_set_in_samplerate(lame, sampleRate);
    lame_set_num_channels(lame, channels);
    lame_set_brate(lame, 320);
    lame_set_quality(lame, 2);
    lame_init_params(lame);

    size_t frames = samples.size() / channels;
    std::vector<short> left(frames), right(frames);
    for (size_t i = 0; i < frames; i++) {
        left[i]  = (short)(std::clamp(samples[i * channels],     -1.0f, 1.0f) * 32767);
        right[i] = (short)(std::clamp(samples[i * channels + (channels > 1 ? 1 : 0)], -1.0f, 1.0f) * 32767);
    }

    size_t mp3BufSize = 1.25 * frames + 7200;
    std::vector<unsigned char> mp3buf(mp3BufSize);
    int written = lame_encode_buffer(lame, left.data(), right.data(), frames, mp3buf.data(), mp3BufSize);
    int flush   = lame_encode_flush(lame, mp3buf.data() + written, mp3BufSize - written);
    lame_close(lame);

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write((char*)mp3buf.data(), written + flush);
    return true;
}

// --- Main: reads a job file produced by the Python orchestrator ---
// Job file format (one line per word):
//   <wav_clip_path> <semitones_shift> <target_duration_sec> <placement_sec>
// Outputs: output.mp3

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: audio_engine <job_file> <output.mp3>
";
        return 1;
    }

    std::ifstream job(argv[1]);
    if (!job) { std::cerr << "Cannot open job file
"; return 1; }

    struct WordJob {
        std::string wavPath;
        double semitones;
        double targetDuration;
        double placementSec;
    };
    std::vector<WordJob> jobs;

    std::string line;
    while (std::getline(job, line)) {
        if (line.empty() || line[0] == '#') continue;
        WordJob w;
        std::istringstream ss(line);
        ss >> w.wavPath >> w.semitones >> w.targetDuration >> w.placementSec;
        jobs.push_back(w);
    }

    if (jobs.empty()) { std::cerr << "No jobs in job file
"; return 1; }

    // Determine total output length
    double totalDuration = 0;
    for (auto& j : jobs) totalDuration = std::max(totalDuration, j.placementSec + j.targetDuration + 0.5);

    // Load first clip to get sampleRate/channels
    int sampleRate = 44100, channels = 2;
    {
        std::vector<float> tmp; int sr, ch;
        if (readAudio(jobs[0].wavPath, tmp, sr, ch)) { sampleRate = sr; channels = ch; }
    }

    size_t totalFrames = (size_t)(totalDuration * sampleRate);
    std::vector<float> master(totalFrames * channels, 0.0f);

    for (auto& j : jobs) {
        std::vector<float> raw; int sr, ch;
        if (!readAudio(j.wavPath, raw, sr, ch)) continue;

        // Pitch shift first (formant preserved = no chipmunk)
        auto shifted = (j.semitones != 0.0)
            ? pitchShift(raw, sr, ch, j.semitones)
            : raw;

        // Time stretch to target duration
        auto stretched = (j.targetDuration > 0.0)
            ? timeStretch(shifted, sr, ch, j.targetDuration)
            : shifted;

        // Mix into master at placement position
        size_t startFrame = (size_t)(j.placementSec * sampleRate);
        size_t clipFrames = stretched.size() / ch;
        for (size_t i = 0; i < clipFrames && (startFrame + i) < totalFrames; i++)
            for (int c = 0; c < channels && c < ch; c++)
                master[(startFrame + i) * channels + c] += stretched[i * ch + c];
    }

    // Normalize to prevent clipping
    float peak = 0;
    for (float s : master) peak = std::max(peak, std::abs(s));
    if (peak > 1.0f) for (float& s : master) s /= peak;

    if (!exportMp3(argv[2], master, sampleRate, channels)) {
        std::cerr << "Failed to write MP3
"; return 1;
    }
    std::cout << "Done: " << argv[2] << "
";
    return 0;
}
