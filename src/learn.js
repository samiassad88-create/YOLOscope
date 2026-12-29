/* ---------- Learn mode, light and dark theme ----------
   Learn mode is for new learners: the map, 3D, the play-through and the image, with every block explained in plain
   words and a dictionary of terms. No equations, no inner layers, no editing. Research mode is the full bench.
   Both settings are kept apart from the project, under their own key. */
const UIKEY = 'yolo-bench-ui';
const UIP = (() => { try { const v = JSON.parse(localStorage.getItem(UIKEY) || '{}'); return v && typeof v === 'object' ? v : {}; } catch { return {}; } })();
const saveUI = () => { try { localStorage.setItem(UIKEY, JSON.stringify(UIP)); } catch { } };
const learn = () => UIP.mode === 'learn';
const themeNow = () => UIP.theme || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
function applyUI() {
  const r = document.documentElement; r.dataset.theme = themeNow(); r.dataset.mode = learn() ? 'learn' : 'research';
  const t = $('theme'); if (t) { const light = themeNow() === 'light'; t.setAttribute('aria-label', light ? 'Switch to dark mode' : 'Switch to light mode'); t.title = t.getAttribute('aria-label'); t.innerHTML = light ? ICON_MOON : ICON_SUN; }
  for (const [id, m] of [['mode-learn', 'learn'], ['mode-research', 'research']]) $(id)?.setAttribute('aria-pressed', String((learn() ? 'learn' : 'research') === m));
}
const ICON_SUN = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
const ICON_MOON = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg>';
function setTheme(t) { UIP.theme = t; saveUI(); applyUI(); D3.theme?.(); draw(); panel(); }
function setUIMode(m) {
  UIP.mode = m; saveUI(); applyUI();
  if (m === 'learn') { if (!['block', 'image', 'terms', 'model'].includes(S.tab)) S.tab = 'block'; if (['inside', 'ledger'].includes(S.view)) { setView('net'); return; } if (I.st.page === 'set') I.st.page = 'one'; }
  draw(); panel(); say(m === 'learn' ? 'Learn mode: plain explanations, no equations or editing. Switch to Research for everything.' : 'Research mode: every part of YOLOscope.');
}

/* Plain words for each block, for a new learner. */
const LEARN_BLOCKS = {
  Conv: 'The basic building step. A small window, the kernel, slides over the feature maps and mixes nearby pixels into new features. Batch normalisation keeps the numbers in a steady range, and the activation (SiLU) decides how much of each feature passes on. With stride 2 it also halves the width and height of the map.',
  DWConv: 'A cheaper convolution. Each channel gets its own small kernel, and channels are not mixed. It saves a lot of work, but a 1 × 1 convolution is needed elsewhere to share information between channels.',
  GhostConv: 'Makes half of its feature maps with a normal convolution and the other half with a cheap step applied to those maps, a kind of "ghost" copy. It gives almost the same result for about half the cost.',
  SCDown: 'A cheap way to shrink the map, from YOLOv10. First a 1 × 1 convolution sets the number of channels, then a depthwise convolution with stride 2 halves the width and height.',
  RepConv: 'Learns with two convolutions side by side, a 3 × 3 and a 1 × 1. After training they are merged into one convolution, so the model learns more but runs at the cost of one.',
  C2f: 'The main feature block of YOLOv8. It splits the feature maps into two parts, sends one part through a chain of small blocks, and keeps the result of every step. Joining all these steps gives rich features at a modest cost.',
  C3: 'The main feature block of YOLOv5. One path goes through a chain of small blocks and the other skips them. The two paths are joined at the end, which helps learning and saves work.',
  C3k2: 'The main feature block of YOLO11 and YOLO26. It follows the same idea as C2f, splitting, refining and joining, but is lighter.',
  A2C2f: 'The attention block of YOLO12. The map is divided into areas, and inside each area every position can look at every other position. This helps the network connect parts of an object that are far apart.',
  C2PSA: 'Adds attention after the backbone. Positions in the map look at each other and decide what matters across the whole image. It works on only half of the channels to stay cheap.',
  SPPF: 'Spatial pyramid pooling (fast). It repeats max pooling three times and joins the results, so each position sees a wider part of the image at almost no cost. This helps with objects of very different sizes.',
  'nn.Upsample': 'Makes the map bigger, usually twice the width and height, by copying values. It adds no new detail. It lets deep features, which know what is in the image, be joined with earlier, sharper maps, which know where.',
  'nn.MaxPool2d': 'Keeps only the strongest value in each small window. The map gets smaller and keeps its most important responses.',
  SEAttn: 'Channel attention (squeeze and excitation). It learns one weight per channel, boosting useful kinds of features and quieting the rest.',
  ECAAttn: 'Efficient channel attention. Like SE, it gives each channel a weight, but it works the weights out with a tiny 1D convolution, so it costs almost nothing.',
  CBAMAttn: 'Two kinds of attention one after the other: first which channels matter, then which positions in the map matter.',
  CoordAttn: 'Coordinate attention. It learns one weight per row and one per column, so the network knows not only which features matter but also where they are.',
  NeckFusion: 'A neck block for experiments. It improves its first input map using information from the other maps connected to it. Each of its parts can be switched off to test what it adds.',
  ShuffleStage: 'ShuffleNetV2 units. Half of the channels pass straight through and the other half are processed; then the channels are shuffled so information mixes. Very cheap.',
  GCNStage: 'Treats the cells of the map as points in a graph. Each cell is linked to the cells that look most similar, even far away, and takes the average of its links.',
  SAGEStage: 'Treats the cells of the map as points in a graph linked to similar cells. Each cell keeps its own features apart from the average of its links, then combines the two.',
  GATStage: 'Graph attention. Cells are linked to similar cells, and the block learns how much each link should count.',
  GraphFormerStage: 'Transformer-style attention, but each cell only looks at the cells it is linked to in a graph of similar cells.',
  Backbone: 'A whole ready-made image network, such as ResNet or MobileNet, used as the backbone. It gives several feature maps of different sizes.',
  Pick: 'Takes one of the feature maps made by the backbone block before it and passes it on.',
  Concat: 'Joins maps of the same width and height by stacking their channels. This is how the network combines features from different places.',
  Detect: 'The head that gives the answer. At each output scale (P3, P4, P5) and in each cell, it predicts whether an object is there, which class it is, and where its bounding box is.',
  /* blocks of other Ultralytics models, measured by the helper */
  RepNCSPELAN4: 'The main feature block of YOLOv9 (GELAN). It splits the maps, refines them through several branches, and joins every branch so that information from all depths is kept.',
  ELAN1: 'A small YOLOv9 block that splits the maps, refines them in steps, and joins all the steps.',
  ADown: 'A YOLOv9 way to halve the map size: half of the channels use average pooling and a convolution, the other half max pooling and a convolution.',
  AConv: 'A YOLOv9 downsampling step: average pooling followed by a convolution with stride 2.',
  SPPELAN: 'The YOLOv9 version of spatial pyramid pooling: repeated pooling widens what each position sees.',
  PSA: 'YOLOv10 attention block: positions in the map look at each other on half of the channels.',
  C2fCIB: 'A YOLOv10 block like C2f, but its small blocks use cheap depthwise convolutions.',
  CBLinear: 'A YOLOv9 helper that splits one map into several parts for later blocks.',
  CBFuse: 'A YOLOv9 helper that resizes and adds maps coming from different blocks.',
  HGStem: 'The first part of the RT-DETR backbone. It turns the image into the first feature maps.',
  HGBlock: 'An RT-DETR backbone block. It stacks light convolutions and joins their outputs.',
  AIFI: 'Transformer attention inside one scale of RT-DETR: every position can look at every other.',
  RTDETRDecoder: 'The RT-DETR head. A transformer decoder looks at the feature maps and outputs a fixed number of object guesses, without the overlap removal (NMS) that YOLO usually needs.',
  v10Detect: 'The YOLOv10 head. It predicts boxes directly, one per object, so no overlap removal (NMS) is needed.',
  Segment: 'A head that finds objects like Detect, and also draws a mask: the exact pixels of each object.',
  Pose: 'A head that finds objects like Detect, and also places keypoints on each one, such as the joints of a person.',
  OBB: 'A head that finds objects with rotated boxes, which fit tilted objects better, as in aerial photos.',
  Classify: 'A head that gives one class for the whole image, with no boxes.',
  WorldDetect: 'A head that finds objects described in words, so new classes can be named without retraining.',
  YOLOEDetect: 'A head that finds objects described by words or example pictures.',
  Bottleneck: 'Two small convolutions with a shortcut that adds the input back, so the block learns only what to change.',
  SPP: 'Spatial pyramid pooling: pools the map with windows of several sizes and joins the results.',
  ResNetLayer: 'A group of ResNet blocks, each with a shortcut that adds its input back.',
  TorchVision: 'A ready-made network from torchvision, used as part of the model.',
};
const STAGE_WORDS = { backbone: 'Backbone: turns the image into features', neck: 'Neck: mixes features of different sizes', head: 'Head: gives the answer' };
function learnText(module) {
  if (LEARN_BLOCKS[module]) return LEARN_BLOCKS[module];
  const d = B.M[module];
  return d?.measured ? `${d.head ? 'A head' : 'A block'} of this Ultralytics model. YOLOscope measured it in PyTorch.` : (d?.about ? d.about + '.' : 'A block of the network.');
}

/* The dictionary. Each term: plain words, and sometimes a small picture. */
const TP = (body, h = 90) => `<svg viewBox="0 0 220 ${h}" width="220" height="${h}" class="tpic" aria-hidden="true">${body}</svg>`;
const tgrid = (x, y, n, s, fill = () => "none") => { let o = ''; for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) o += `<rect x="${x + c * s}" y="${y + r * s}" width="${s}" height="${s}" fill="${fill(r, c)}" stroke="currentColor" stroke-opacity=".35"/>`; return o; };
const TERMS = [
  ['Basics', [
    ['pixel', 'Pixel', 'The smallest dot of an image. A colour image has three numbers per pixel: red, green and blue.'],
    ['feature-map', 'Feature map', 'A grid of numbers made by a layer. Each number says how strongly a feature, such as an edge, a corner or a copper pad, appears at that place. Bright means strong.', TP(tgrid(10, 10, 6, 11, (r, c) => (r + c) % 3 ? 'none' : '#3b82f6aa') + `<text x="90" y="40" class="tt">one map:</text><text x="90" y="58" class="tt">where one feature is</text>`)],
    ['channel', 'Channel', 'One feature map in a stack. A block that gives "128 × 80 × 80" gives 128 maps, each 80 × 80 cells: 128 different features, each with its own map.', TP([0, 1, 2, 3].map(i => `<rect x="${20 + i * 10}" y="${10 + i * 8}" width="60" height="50" fill="var(--raise)" stroke="currentColor" stroke-opacity=".6"/>`).join('') + '<text x="120" y="45" class="tt">a stack of maps</text>')],
    ['cnn', 'CNN', 'Convolutional neural network: a network built mostly from convolutions. Early layers find simple patterns such as edges; deeper layers combine them into parts and whole objects. YOLO is a CNN.'],
    ['layer', 'Layer and block', 'A layer is one operation, such as a convolution. A block is a small group of layers that work together, such as C2f. The map in YOLOscope shows blocks.'],
    ['parameter', 'Parameters', 'The numbers the network learns in training, mostly the kernel weights. More parameters can learn more, but need more memory and data.'],
  ]],
  ['Operations', [
    ['convolution', 'Convolution', 'A small window of learned weights, the kernel, slides over the map. At each position it multiplies the numbers under it by its weights and adds them up, giving one number of the next map. Same weights everywhere, so a pattern is found wherever it is.', TP(tgrid(10, 10, 6, 11) + '<rect x="21" y="21" width="33" height="33" fill="#D85A3033" stroke="#D85A30" stroke-width="2"/>' + '<path d="M80 38h30" stroke="currentColor" marker-end="url(#ta)"/>' + tgrid(125, 15, 4, 13, (r, c) => r === 0 && c === 0 ? '#534AB766' : 'none') + '<defs><marker id="ta" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>')],
    ['kernel', 'Kernel', 'The small window of weights used by a convolution, usually 3 × 3 or 1 × 1. A 3 × 3 kernel looks at 9 neighbouring cells at once. Its weights are learned in training.'],
    ['stride', 'Stride', 'How many cells the kernel moves at each step. Stride 1 keeps the map size. Stride 2 skips every other position, so the next map has half the width and height.', TP(tgrid(10, 15, 6, 10) + '<rect x="10" y="15" width="30" height="30" fill="none" stroke="#D85A30" stroke-width="2"/><rect x="30" y="15" width="30" height="30" fill="none" stroke="#D85A30" stroke-width="2" stroke-dasharray="3 2"/><text x="90" y="35" class="tt">stride 2: jump two cells</text><text x="90" y="53" class="tt">6 × 6 → 3 × 3</text>', 80)],
    ['padding', 'Padding', 'A border of zeros added around the map so the kernel can also be centred on the edge cells. With padding, a 3 × 3 kernel at stride 1 keeps the map size.'],
    ['pooling', 'Pooling', 'Shrinks a map by summarising each small window with one number: its largest value (max pooling) or its average (average pooling). It has no weights to learn.', TP(tgrid(10, 15, 4, 14, (r, c) => r < 2 && c < 2 ? '#1D9E7533' : 'none') + '<text x="17" y="33" class="tt">1</text><text x="31" y="33" class="tt">5</text><text x="17" y="47" class="tt">3</text><text x="31" y="47" class="tt">2</text><path d="M80 37h30" stroke="currentColor"/>' + tgrid(125, 23, 2, 14, (r, c) => r === 0 && c === 0 ? '#1D9E7533' : 'none') + '<text x="129" y="34" class="tt">5</text><text x="165" y="40" class="tt">max of 4</text>', 80)],
    ['upsampling', 'Upsampling', 'Makes a map larger, usually twice the width and height, by repeating values. It adds no new detail.'],
    ['concatenation', 'Concatenation', 'Joining maps of the same size by stacking their channels: 64 maps and 128 maps give 192 maps.'],
    ['activation', 'Activation (SiLU)', 'A simple curve applied to every number after a convolution. It lets the network learn shapes that a straight sum cannot. SiLU passes positive values almost unchanged and squeezes negative values toward zero.', TP('<path d="M10 60H210M110 10V80" stroke="currentColor" stroke-opacity=".35"/><path d="M15 59C60 59 90 66 110 60S150 30 205 12" fill="none" stroke="#3b82f6" stroke-width="2.5"/><text x="150" y="70" class="tt">SiLU</text>', 85)],
    ['batch-norm', 'Batch normalisation', 'Rescales the numbers of each channel to a steady range. This makes training faster and more stable.'],
    ['attention', 'Attention', 'Lets each position of a map weigh every other position (or each channel weigh the others) and take more from the important ones. It helps connect parts of the image that are far apart.'],
    ['skip', 'Skip connection', 'A path that carries a map past some layers and joins or adds it later. It keeps early details and makes deep networks easier to train. On the map it is drawn as an orange line.'],
  ]],
  ['How YOLO is built', [
    ['backbone', 'Backbone', 'The first part. It turns the image into feature maps, getting smaller and deeper: fewer cells, more channels.'],
    ['neck', 'Neck', 'The middle part. It mixes the maps of different sizes, so small, sharp maps learn from deep, meaningful ones and the other way round.'],
    ['head', 'Head', 'The last part. It turns the feature maps into the answer: boxes, classes and confidence.', TP(['Backbone', 'Neck', 'Head'].map((t, i) => `<rect x="${8 + i * 72}" y="25" width="62" height="34" rx="5" fill="${['#3b82f655', '#8b5cf655', '#10b98155'][i]}" stroke="currentColor" stroke-opacity=".4"/><text x="${39 + i * 72}" y="46" text-anchor="middle" class="tt">${t}</text>`).join(''), 80)],
    ['scale', 'Scales P3, P4, P5', 'The output maps of different sizes. P3 has one cell per 8 × 8 pixels and finds small objects; P4 per 16 × 16; P5 per 32 × 32 and finds large objects. P2 (4 × 4) is added for very small objects.', TP([[10, 8, 'P3: 8 px'], [80, 16, 'P4: 16 px'], [150, 32, 'P5: 32 px']].map(([x, s, t]) => `<rect x="${x}" y="10" width="56" height="56" fill="none" stroke="currentColor" stroke-opacity=".5"/>${(() => { let o = ''; const n = 56 / (s / 2); for (let i = 1; i < n; i++) o += `<path d="M${x + i * s / 2} 10v56M${x} ${10 + i * s / 2}h56" stroke="currentColor" stroke-opacity=".2"/>`; return o; })()}<text x="${x}" y="82" class="tt">${t}</text>`).join(''), 90)],
    ['receptive-field', 'Receptive field', 'The part of the image that can affect one cell of a map. It grows with every layer. Deep cells see large areas, which is good for big objects, but a tiny defect becomes a small part of what they see.'],
    ['anchor-free', 'Anchor-free', 'Modern YOLO models predict boxes directly from each cell, without a list of preset box shapes (anchors).'],
    ['dfl', 'DFL', 'Distribution focal loss: instead of one number for each box side, the head predicts a small spread of likely positions. This gives more precise boxes.'],
    ['nms', 'NMS', 'Non-maximum suppression: when several boxes cover the same object, it keeps the most confident one and removes the others. YOLOv10 and YOLO26 do not need it.'],
  ]],
  ['Results', [
    ['bbox', 'Bounding box', 'The rectangle drawn around a found object, given by its centre, width and height.'],
    ['confidence', 'Confidence', 'How sure the model is that a box holds an object of that class, from 0 to 1.'],
    ['iou', 'IoU', 'Intersection over union: how well two boxes overlap. The shared area divided by the total area they cover. 1 means a perfect match, 0 means no overlap.', TP('<rect x="30" y="15" width="80" height="55" fill="#5fd3f333" stroke="#5fd3f3" stroke-width="2"/><rect x="65" y="30" width="80" height="50" fill="#ff704333" stroke="#ff7043" stroke-width="2" stroke-dasharray="5 3"/><text x="160" y="45" class="tt">overlap</text><text x="160" y="62" class="tt">÷ both</text>', 90)],
    ['precision', 'Precision', 'Of all the boxes the model gives, the share that are right. Low precision means many false alarms.'],
    ['recall', 'Recall', 'Of all the real objects, the share the model finds. Low recall means many misses.'],
    ['map50', 'mAP50', 'Mean average precision at IoU 0.50: a box counts as right if it overlaps the true box by at least half. The main score for "did it find the object?".'],
    ['map5095', 'mAP50-95', 'The average of mAP over IoU thresholds from 0.50 to 0.95. Stricter: it also rewards boxes that are placed precisely.'],
  ]],
  ['Size and speed', [
    ['gflops', 'GFLOPs', 'Billions of calculations for one image. A rough measure of how much work the model needs. Fewer means faster on the same hardware.'],
    ['fps', 'FPS', 'Frames per second: how many images the model handles each second on a given device. Real-time video needs about 25 to 30.'],
    ['model-size', 'Model size (n, s, m, l, x)', 'The same design in five sizes, from nano to extra large. Bigger sizes have more channels and repeats: more accurate, but slower.'],
  ]],
];
const TERM_BY_ID = Object.fromEntries(TERMS.flatMap(([, list]) => list.map(t => [t[0], t])));
/* words in block texts that open a term */
const TERM_WORDS = [['feature maps', 'feature-map'], ['feature map', 'feature-map'], ['kernel', 'kernel'], ['convolutions', 'convolution'], ['convolution', 'convolution'], ['stride 2', 'stride'], ['stride', 'stride'], ['channels', 'channel'], ['channel', 'channel'], ['batch normalisation', 'batch-norm'], ['activation', 'activation'], ['attention', 'attention'], ['max pooling', 'pooling'], ['average pooling', 'pooling'], ['pooling', 'pooling'], ['bounding box', 'bbox'], ['backbone', 'backbone'], ['NMS', 'nms'], ['keypoints', 'bbox'], ['P3, P4, P5', 'scale'], ['shortcut', 'skip']];
function linkTerms(text) {
  let out = esc(text); const used = new Set();
  for (const [w, id] of TERM_WORDS) {
    if (used.has(id)) continue;
    const re = new RegExp(`(^|[^\\w>-])(${w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})(?![\\w<])`, 'i');
    if (re.test(out)) { out = out.replace(re, `$1<button class="term" data-term="${id}">$2</button>`); used.add(id); }
  }
  return out;
}

const sizeWords = s => !s ? '' : s.length === 3 ? `${s[0]} map${s[0] > 1 ? 's' : ''} of ${s[1]} × ${s[2]}` : s.join(' × ');
function learnBlockPanel() {
  const n = node();
  if (!n) return `<h2>Explore the network</h2><p>Each box on the map is one block of ${esc(G().name)}. Click a block to see what it does.</p><p class="dim">The image goes in at the top left, gets smaller and deeper through the <button class="term" data-term="backbone">backbone</button>, is mixed in the <button class="term" data-term="neck">neck</button>, and the <button class="term" data-term="head">head</button> gives the boxes.</p><p class="dim">Press <b>3D</b> and the play button to watch an image travel through the layers, or open <b>Image</b> to see what the model finds. The <b>Terms</b> tab explains every word.</p>`;
  const g = G(), i = B.at(g, n.id), r = ev.nodes[n.id], sec = B.sectionName(n), ins = n.from.map(f => f === B.INPUT ? { out: [3, S.img, S.img], img: true } : ev.nodes[f]);
  let o = `<h2>${i}. ${esc(n.module)}</h2><p class="dim small">${esc(STAGE_WORDS[sec] || sec)}</p><p>${linkTerms(learnText(n.module))}</p>`;
  if (r && r.out && !r.errors.length) {
    const inS = ins[0]?.out, outS = r.out;
    o += '<h3>What goes in and out</h3>';
    o += `<p>In: ${ins.map(s => s.img ? `the image, ${S.img} × ${S.img} pixels, 3 colour channels` : sizeWords(s.out)).map(esc).join(' and ')}.<br>Out: ${esc(r.vector ? `the answer, ${r.out.join(' × ')} numbers` : r.maps ? `${r.maps.length} maps` : sizeWords(outS))}.</p>`;
    if (inS && outS.length === 3 && inS.length === 3 && !r.vector) {
      const notes = [];
      if (outS[1] < inS[1]) notes.push(`The map gets smaller: ${inS[1]} × ${inS[2]} → ${outS[1]} × ${outS[2]}. Each cell now stands for ${Math.round(S.img / outS[1])} × ${Math.round(S.img / outS[1])} pixels of the image.`);
      if (outS[1] > inS[1]) notes.push(`The map gets bigger: ${inS[1]} × ${inS[2]} → ${outS[1]} × ${outS[2]}.`);
      if (outS[0] > inS[0] && ins.length === 1) notes.push(`More channels: ${inS[0]} → ${outS[0]} kinds of features.`);
      if (outS[0] < inS[0] && ins.length === 1) notes.push(`Fewer channels: ${inS[0]} → ${outS[0]}, which saves work later.`);
      if (n.module === 'Concat') notes.push(`The ${ins.length} inputs are stacked: ${ins.map(s => s.out[0]).join(' + ')} = ${outS[0]} channels.`);
      if (notes.length) o += `<p class="dim">${notes.map(esc).join('<br>')}</p>`;
    }
    const tp = ev.params || 1, share = (r.params / tp * 100);
    o += `<p class="dim small">This block holds ${share < .1 ? 'less than 0.1' : share.toFixed(1)}% of the model's learned numbers (<button class="term" data-term="parameter">parameters</button>).</p>`;
  } else if (r?.errors.length) o += `<div class="alert">This block does not fit here: ${esc(r.errors[0])}</div>`;
  if (kernelable(n) && r?.out && !r.errors.length) o += `<div class="row"><button data-act="kernel" style="flex:1">Watch the kernel</button></div><p class="dim small">See the kernel slide over the image and build the next map, one pixel at a time.</p>`;
  if (B.isHead(n) && r?.strides) o += `<p class="dim">It answers at ${r.strides.length} scales: ${r.strides.map(s => `P${Math.log2(s)} (one cell = ${s} × ${s} px)`).join(', ')}. See <button class="term" data-term="scale">scales</button>.</p>`;
  return o;
}

function termsPanel() {
  let o = '<h2>Terms</h2><p class="dim">The words you meet when learning YOLO, in plain language.</p>';
  for (const [group, list] of TERMS) {
    o += `<h3>${esc(group)}</h3>`;
    for (const [id, name, text, pic] of list) o += `<div class="termbox${S.term === id ? ' on' : ''}" id="term-${id}"><b>${esc(name)}</b><p>${esc(text)}</p>${pic || ''}</div>`;
  }
  return o;
}
function openTerm(id) { if (!TERM_BY_ID[id]) return; S.term = id; S.tab = 'terms'; panel(); requestAnimationFrame(() => $(`term-${id}`)?.scrollIntoView({ block: 'center', behavior: 'smooth' })); }

function learnModelPanel() {
  const g = G();
  return `<h2>Choose a model to explore</h2><p class="dim">Each YOLO version is a different design. Pick one, then click its blocks on the map.</p>
  <div class="row"><select id="basekey" aria-label="Model">${Object.entries(B.BASE).map(([k, b]) => `<option value="${k}">${b.label}</option>`).join('')}</select><button data-act="baseline">Open</button></div>
  <p class="dim small">Now open: ${esc(g.name)}, ${N(ev.params)} <button class="term" data-term="parameter">parameters</button>, ${ev.gflops.toFixed(1)} <button class="term" data-term="gflops">GFLOPs</button>.</p>
  <h3>Size</h3><p class="dim">The <b>Scale</b> menu at the top switches between the sizes of the same design (<button class="term" data-term="model-size">n, s, m, l, x</button>). Watch the map: the blocks stay the same, but the number of channels grows.</p>
  ${typeof H !== 'undefined' && H.ok ? ultraHTML() : ''}`;
}
