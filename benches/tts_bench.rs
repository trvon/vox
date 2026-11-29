use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_split_sentences(c: &mut Criterion) {
    let short = "Hello world.";
    let medium = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth one.";
    let long = "The quick brown fox jumps over the lazy dog. \
                She sells seashells by the seashore. \
                Peter Piper picked a peck of pickled peppers. \
                How much wood would a woodchuck chuck. \
                The rain in Spain falls mainly on the plain. \
                Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo.";

    let mut group = c.benchmark_group("split_sentences");
    group.bench_function("1_sentence", |b| {
        b.iter(|| vox::tts::split_sentences(black_box(short)))
    });
    group.bench_function("5_sentences", |b| {
        b.iter(|| vox::tts::split_sentences(black_box(medium)))
    });
    group.bench_function("paragraph", |b| {
        b.iter(|| vox::tts::split_sentences(black_box(long)))
    });
    group.finish();
}

fn bench_voice_resolution(c: &mut Criterion) {
    let mut group = c.benchmark_group("voice_resolution");
    group.bench_function("known_voice", |b| {
        b.iter(|| vox::tts::resolve_voice_id(black_box("af_heart")))
    });
    group.bench_function("last_voice", |b| {
        b.iter(|| vox::tts::resolve_voice_id(black_box("bm_lewis")))
    });
    group.bench_function("numeric_fallback", |b| {
        b.iter(|| vox::tts::resolve_voice_id(black_box("15")))
    });
    group.bench_function("unknown_voice", |b| {
        b.iter(|| vox::tts::resolve_voice_id(black_box("nonexistent")))
    });
    group.finish();
}

fn bench_speech_polish(c: &mut Criterion) {
    let markdown = "# Mobile Sprint\n\n\
        - [x] Ship `simeon_v1_384` -> 16ms search on [yamsmemory.ai](https://yamsmemory.ai)\n\
        Hash: 5d084475f9a01b2c3d4e\n\n\
        ```rust\nfn main() { println!(\"skip\"); }\n```\n\n\
        Read https://github.com/trvon/yams for details.";

    let mut group = c.benchmark_group("speech_polish");
    group.bench_function("normalize_markdown_for_speech", |b| {
        b.iter(|| vox::tts::normalize_for_speech(black_box(markdown)))
    });
    let base_pcm: Vec<f32> = (0..24_000)
        .map(|i| 0.08 * (i as f32 * 0.05).sin())
        .collect();
    group.bench_function("polish_1s_24khz_pcm", |b| {
        b.iter(|| {
            let mut buf = base_pcm.clone();
            vox::tts::polish_tts_pcm(black_box(&mut buf), 24_000);
            buf
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_split_sentences,
    bench_voice_resolution,
    bench_speech_polish
);
criterion_main!(benches);
