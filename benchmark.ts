import { performance } from "node:perf_hooks";

async function simulateSequential(emptyRecordIds: string[]) {
  let cleanedRows = 0;
  for (const recordId of emptyRecordIds) {
    try {
      await new Promise((resolve) => setTimeout(resolve, 50)); // simulate API latency
      cleanedRows++;
    } catch (err) {
      // log
    }
  }
  return cleanedRows;
}

async function simulateConcurrent(emptyRecordIds: string[]) {
  let cleanedRows = 0;
  await Promise.all(
    emptyRecordIds.map(async (recordId) => {
      try {
        await new Promise((resolve) => setTimeout(resolve, 50)); // simulate API latency
        cleanedRows++;
      } catch (err) {
        // log
      }
    })
  );
  return cleanedRows;
}

async function main() {
  const ids = Array.from({ length: 10 }, (_, i) => `record_${i}`);

  const startSeq = performance.now();
  await simulateSequential(ids);
  const endSeq = performance.now();
  console.log(`Sequential: ${(endSeq - startSeq).toFixed(2)}ms`);

  const startConc = performance.now();
  await simulateConcurrent(ids);
  const endConc = performance.now();
  console.log(`Concurrent: ${(endConc - startConc).toFixed(2)}ms`);
}

main();