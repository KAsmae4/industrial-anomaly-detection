// Shows the probable defect type after each /inspect response of the existing page.
(() => {
  const original = window.fetch.bind(window);
  function show(result) {
    let box = document.getElementById("defect-type-box");
    if (!box) {
      box = document.createElement("div");
      box.id = "defect-type-box";
      box.setAttribute("role", "status");
      box.style.cssText = "position:fixed;right:16px;bottom:16px;z-index:9999;max-width:320px;" +
        "padding:14px 18px;border-radius:10px;background:#10242d;color:#fff;" +
        "font:15px/1.4 system-ui,sans-serif;box-shadow:0 6px 24px rgba(0,0,0,.25)";
      document.body.appendChild(box);
    }
    const defect = result.defect_type;
    let title, detail = "";
    if (result.decision !== "ANOMALY") {
      title = "Type : Normal (aucun défaut détecté)";
      if (defect) detail = "Indicatif seulement, défaut le plus ressemblant : " + defect.label;
    } else if (!defect) {
      title = "Anomalie : type non disponible";
    } else {
      title = "Type probable : " + defect.label;
      detail = "Confiance " + (defect.certain ? "correcte" : "faible") +
        " · similarité : " + defect.similarity.toFixed(2);
    }
    box.replaceChildren();
    for (const [text, weight] of [[title, "700"], [detail, "400"]]) {
      const line = document.createElement("div");
      line.textContent = text;
      line.style.fontWeight = weight;
      box.appendChild(line);
    }
  }
  window.fetch = async (...args) => {
    const response = await original(...args);
    const url = String(args[0] && args[0].url || args[0]);
    if (url.includes("/inspect/")) {
      document.getElementById("defect-type-box")?.remove();
      if (response.ok) response.clone().json().then(show).catch(() => {});
    }
    return response;
  };
})();