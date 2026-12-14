// Keep the native MLX model resident. The private socket keeps log output
// separate from the line-delimited JSON protocol.
import { Socket } from 'node:net';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

const [, , modulePath, checkpoint, fd] = process.argv;
const channel = new Socket({ fd: Number(fd), readable: true, writable: true });
const send = (value) => channel.write(JSON.stringify(value) + '\n');
const { ClefModel } = await import(pathToFileURL(modulePath));
const model = await ClefModel.load(checkpoint);
try {
  const lines = createInterface({ input: channel, crlfDelay: Infinity });
  send({ ready: true });
  for await (const line of lines) {
    try {
      send(await model.decideRaw(line));
    } catch (error) {
      const invalid = error.message?.includes('Invalid CLEF request:');
      send({ error: invalid ? error.message : 'Clef 2 inference failed', invalid });
    }
  }
} finally {
  await model.dispose();
  channel.end();
}
