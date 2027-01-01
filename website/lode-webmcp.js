(function () {
  "use strict";
  if (typeof navigator === "undefined" || !navigator.modelContext || typeof navigator.modelContext.registerTool !== "function") {
    return;
  }
  var mc = navigator.modelContext;
  var base = "/minimage/";
  try {
    mc.registerTool({
      name: "minimage_get_page_context",
      description: "Return title, canonical URL, meta description, and top headings for the current minimage documentation page.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      annotations: { readOnlyHint: true, idempotentHint: true },
      execute: function () {
        var canonical = document.querySelector('link[rel="canonical"]');
        var desc = document.querySelector('meta[name="description"]');
        var headings = Array.prototype.slice.call(document.querySelectorAll("h1, h2, h3")).slice(0, 24).map(function (h) {
          return { level: h.tagName.toLowerCase(), id: h.id || "", text: (h.textContent || "").trim() };
        });
        return {
          title: document.title,
          url: canonical ? canonical.href : window.location.href,
          description: desc ? desc.content : "",
          headings: headings
        };
      }
    });
    mc.registerTool({
      name: "minimage_open_doc_summary",
      description: "Fetch the minimage Markdown documentation summary.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      annotations: { readOnlyHint: true, idempotentHint: true },
      execute: function () {
        return fetch(base + "llms.txt").then(function (r) { return r.text(); }).then(function (text) {
          return { url: base + "llms.txt", markdown: text };
        });
      }
    });
  } catch (_err) {
    /* Ignore duplicate or unsupported WebMCP registration. */
  }
})();
