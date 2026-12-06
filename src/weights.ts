/** Pretrained LearnedOptimizer weights (width 96, depth 1), as written by tools/convert_checkpoint.py. */
export interface OptimizerWeights {
  width: number;
  initialScale: number;
  tensors: Record<string, { shape: number[]; data: Float32Array }>;
}

export function parseWeights(buffer: ArrayBuffer): OptimizerWeights {
  const bytes = new Uint8Array(buffer);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== 'NEDO') {
    throw new Error('three-drape: not a three-drape weights file');
  }
  const headerLength = new DataView(buffer).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength)));
  const floats = new Float32Array(buffer.slice(8 + headerLength));
  if (header.config.width !== 96 || header.config.depth !== 1) {
    throw new Error('three-drape: only the width-96, depth-1 network is supported');
  }
  const tensors: OptimizerWeights['tensors'] = {};
  for (const [name, info] of Object.entries<{ shape: number[]; offset: number }>(header.tensors)) {
    const size = info.shape.reduce((a, b) => a * b, 1);
    tensors[name] = { shape: info.shape, data: floats.subarray(info.offset, info.offset + size) };
  }
  return { width: header.config.width, initialScale: header.config.initial_scale, tensors };
}

export async function loadWeights(url: string | URL): Promise<OptimizerWeights> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`three-drape: could not fetch weights from ${url} (${response.status})`);
  return parseWeights(await response.arrayBuffer());
}
