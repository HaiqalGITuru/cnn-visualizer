// Animation stages (seconds at speed 1.0). Used by the big screen (animation) and the tablet (when to reveal the answer).
export const STAGES = [
  { key: 'input', dur: 2.2, title: 'Input', caption: 'Your drawing is shrunk to 32 × 32 pixels' },
  { key: 'conv1', dur: 5.5, title: 'Convolution 1', caption: '8 filters of 3×3 sweep the image, looking for lines and edges' },
  { key: 'conv2', dur: 4.5, title: 'Convolution 2', caption: '16 filters combine lines into corners and curves' },
  { key: 'conv3', dur: 3.8, title: 'Convolution 3', caption: '32 filters recognize parts of the shape' },
  { key: 'conv4', dur: 3.2, title: 'Convolution 4', caption: 'A 2 × 2 summary of the whole drawing' },
  { key: 'flat', dur: 2.4, title: 'Flatten', caption: 'All features are lined up into a single row of 128 numbers' },
  { key: 'fc', dur: 3.4, title: 'Dense layer', caption: '64 neurons weigh all features at once' },
  { key: 'out', dur: 2.6, title: 'Output', caption: 'A score for every shape — the highest one is the answer' },
  { key: 'result', dur: 6.0, title: 'Result', caption: '' },
];

// time (seconds, speed 1.0) until the answer is announced = start of the 'result' stage
export const ANNOUNCE_AT = STAGES.slice(0, -1).reduce((a, s) => a + s.dur, 0) + 0.6;
export const TOTAL = STAGES.reduce((a, s) => a + s.dur, 0);
