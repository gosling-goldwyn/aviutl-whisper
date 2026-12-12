import { ALL_FORMATS, CanvasSink, Input, UrlSource } from 'mediabunny';

export function openInput(url) {
    return new Input({ source: new UrlSource(url, {
        maxCacheSize: 1024 * 1024, parallelism: 1,
        getRetryDelay: () => null, // Missing local files must fail without retries.
    }), formats: ALL_FORMATS });
}

// Decode on the output frame grid. Sequential playback and export reuse a decoder,
// while a seek starts a new iterator at the requested frame.
export class OpeningVideo {
    constructor(url, { width, height, fps }, end) {
        this.url = url;
        this.size = { width, height };
        this.fps = fps;
        this.frames = Math.round(end * fps);
    }

    async initialize() {
        this.input = openInput(this.url);
        const track = await this.input.getPrimaryVideoTrack();
        if (!track || !await track.canDecode()) {
            throw new Error('オープニングの映像をデコードできません。H.264のMP4を選択してください');
        }
        this.origin = await track.getFirstTimestamp();
        this.sink = new CanvasSink(track, { ...this.size, fit: 'contain', poolSize: 2 });
    }

    *timestamps(start) {
        for (let i = start; i < this.frames; i++) yield this.origin + i / this.fps;
    }

    async frameAt(time) {
        const index = Math.min(this.frames - 1, Math.floor(time * this.fps + 1e-8));
        const current = this.stream;
        if (current && (current.busy || index < current.index || index > current.index + 5)) this.stop();
        const stream = this.stream ??= {
            iterator: this.sink.canvasesAtTimestamps(this.timestamps(index)), index: index - 1,
        };
        stream.busy = true;
        try {
            while (stream.index < index) {
                const { value } = await stream.iterator.next();
                if (stream !== this.stream) return;
                if (!value) throw new Error('オープニングの映像を読み込めません');
                stream.canvas = value.canvas;
                stream.index++;
            }
            return stream.canvas;
        } finally { stream.busy = false; }
    }

    stop() {
        if (!this.stream) return;
        void this.stream.iterator.return().catch(() => {});
        this.stream = null;
    }

    dispose() {
        this.stop();
        this.input?.dispose();
    }
}
