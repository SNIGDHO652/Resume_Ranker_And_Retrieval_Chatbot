export async function readFile(file) {
  if (file.size > 8 * 1024 * 1024) throw Error("Each file must be under 8 MB.");
  if (/\.txt$/i.test(file.name)) return (await file.text()).trim();
  if (!/\.pdf$/i.test(file.name)) throw Error("Choose a PDF or TXT file.");
  const pdf = await import("./runtime/pdf.min.mjs");
  pdf.GlobalWorkerOptions.workerSrc = "/runtime/pdf.worker.min.mjs";
  const task = pdf.getDocument({
    data: new Uint8Array(await file.arrayBuffer()),
    isEvalSupported: false,
    disableFontFace: true,
    useSystemFonts: false,
  });
  try {
    const doc = await task.promise;
    if (doc.numPages > 25) throw Error("Limit each PDF to 25 pages.");
    const pages = [];
    for (let i = 1; i <= doc.numPages; i++) {
      const page = await doc.getPage(i);
      const { items } = await page.getTextContent();
      pages.push(
        items
          .map((item) =>
            item.str ? item.str + (item.hasEOL ? "\n" : " ") : "",
          )
          .join("")
          .trim(),
      );
      page.cleanup();
    }
    return pages.join("\f").trim();
  } finally {
    await task.destroy();
  }
}
