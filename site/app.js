/* Replay page. Reads window.REPLAY (site/replay.js, made by scripts/export_replay.py) and draws it.
   Everything is built with textContent / createElement, never innerHTML, so no data can inject markup. */
(function () {
  "use strict";

  var D = window.REPLAY;
  var root = document.getElementById("explorer");
  if (!D || !root) { return; }

  // ---------- small helpers ----------
  function el(tag, attrs, kids) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") { n.textContent = attrs[k]; }
      else if (k === "class") { n.className = attrs[k]; }
      else { n.setAttribute(k, attrs[k]); }
    });
    (kids || []).forEach(function (c) { if (c) { n.appendChild(typeof c === "string" ? document.createTextNode(c) : c); } });
    return n;
  }
  function pct(a, b) { return b ? (100 * a / b).toFixed(0) + "%" : "n/a"; }

  // Filtering is plain logic over the data, kept in a function so it is easy to test.
  function rowFor(method, i) { return D.results[method][i]; }
  function matches(kind, i) {
    var ids = D.methods.map(function (m) { return m.id; });
    var rows = ids.map(function (id) { return rowFor(id, i); });
    var gold = D.questions[i].gold;
    if (kind === "wrong") { return rows.some(function (r) { return r.decision !== gold; }); }
    if (kind === "unsupported") { return rows.some(function (r) { return r.all_supported === false; }); }
    if (kind === "differ") { return rows.some(function (r) { return r.decision !== rows[0].decision; }); }
    return true;
  }
  window.__replayTest = { matches: matches };

  // ---------- summary table ----------
  var tbody = document.querySelector("#summary tbody");
  D.methods.forEach(function (m) {
    var accBar = el("span", { class: "bar", "aria-hidden": "true" }, [el("span")]);
    accBar.firstChild.style.width = (100 * m.accuracy).toFixed(0) + "%";
    tbody.appendChild(el("tr", {}, [
      el("th", { scope: "row", text: m.name }),
      el("td", { class: "num" }, [m.correct + " / " + m.n + " (" + pct(m.correct, m.n) + ")", accBar]),
      el("td", { class: "num", text: m.supported + " / " + m.sentences + " (" + pct(m.supported, m.sentences) + ")" }),
      el("td", { class: "num", text: m.source_retrieved + " / " + m.n }),
      el("td", { class: "num", text: m.comparisons.toLocaleString("en-US") }),
      el("td", { class: "num", text: "1" })
    ]));
  });
  document.getElementById("sum-intro").textContent =
    "Same " + D.questions.length + " PubMedQA yes/no/maybe questions, same pool of 1,100 abstracts, same LLM and same prompt. " +
    "Only the retrieval step differs.";
  var notes = document.getElementById("sum-notes");
  [
    "Always answering \u201cyes\u201d would be right " + (100 * D.majority).toFixed(0) + "% of the time (" + D.gold_counts.yes +
      " yes, " + D.gold_counts.no + " no, " + D.gold_counts.maybe + " maybe), so that is the number to beat.",
    "Each figure is one logged run. Accuracy is capped by the data: PubMedQA leaves out each abstract\u2019s conclusion, " +
      "so even with the right abstract retrieved, the answers are right only about 60\u201367% of the time.",
    "The tag tree\u2019s saving is in similarity comparisons, which are cheap local arithmetic. Its LLM cost is the same single call as flat RAG; " +
      "the saving against the public repository\u2019s one-call-per-summary scan is far larger (see the repository)."
  ].forEach(function (t) { notes.appendChild(el("li", { text: t })); });

  // ---------- question picker ----------
  var qsel = document.getElementById("qsel");
  var filt = document.getElementById("filter");
  var prev = document.getElementById("prev");
  var next = document.getElementById("next");
  var shown = [];     // question indexes passing the filter
  var pos = 0;        // position inside `shown`

  function refreshList(keep) {
    var kind = filt.value;
    shown = [];
    for (var i = 0; i < D.questions.length; i++) { if (matches(kind, i)) { shown.push(i); } }
    qsel.textContent = "";
    shown.forEach(function (i) {
      var t = D.questions[i].question;
      qsel.appendChild(el("option", { value: String(i), text: (i + 1) + ". " + (t.length > 90 ? t.slice(0, 87) + "..." : t) }));
    });
    document.getElementById("count").textContent = shown.length + " of " + D.questions.length + " questions match.";
    if (!shown.length) { pos = 0; draw(); return; }
    var at = shown.indexOf(keep);
    pos = at >= 0 ? at : 0;
    qsel.value = String(shown[pos]);
    draw();
  }

  // ---------- one method's column ----------
  function evidenceItem(e, withText) {
    var mark;
    if (!e.valid) { mark = el("span", { class: "badge warn" }, ["! Citation does not point at a retrieved passage"]); }
    else if (e.supported === true) { mark = el("span", { class: "badge good" }, ["\u2713 Supported"]); }
    else if (e.supported === false) { mark = el("span", { class: "badge bad" }, ["\u2717 Not supported"]); }
    else { mark = el("span", { class: "badge plain" }, [e.valid ? "Not checked" : "Bad citation"]); }
    var row = el("div", { class: "row" }, [mark]);
    if (e.p !== null && e.p !== undefined) { row.appendChild(el("span", { class: "small", text: "entailment " + e.p.toFixed(2) })); }
    row.appendChild(el("span", { class: "small", text: e.cites.length ? "cites " + e.cites.map(function (c) { return "[" + c + "]"; }).join(", ") : "no citation" }));
    var li = el("li", {}, [row]);
    if (withText && e.text) { li.appendChild(el("p", { class: "quote", text: e.text })); }
    return li;
  }

  function column(m, i) {
    var r = rowFor(m.id, i);
    var gold = D.questions[i].gold;
    var ok = r.decision === gold;
    var col = el("section", { class: "col", "aria-label": m.name }, [
      el("h4", { text: m.name }),
      el("p", { class: "what", text: m.what }),
      el("div", { class: "answer" }, [
        el("span", { class: "decision", text: r.decision }),
        ok ? el("span", { class: "badge good" }, ["\u2713 Matches the reference"])
           : el("span", { class: "badge bad" }, ["\u2717 Differs from the reference"])
      ])
    ]);

    col.appendChild(el("p", { class: "sub", text: "Cited evidence" }));
    if (!r.evidence.length) {
      col.appendChild(el("p", { class: "small", text: "The model gave no parsable evidence sentence." }));
    } else {
      var ul = el("ul", { class: "ev" });
      r.evidence.forEach(function (e) { ul.appendChild(evidenceItem(e, D.with_text)); });
      col.appendChild(ul);
      if (!D.with_text) {
        col.appendChild(el("p", { class: "small", text: "The sentence text is not shown, because it is copied from PubMed abstracts. Open a source link below to read the abstract." }));
      }
    }

    col.appendChild(el("p", { class: "sub", text: "Passages retrieved" }));
    var src = el("ol", { class: "src" });
    r.retrieved.forEach(function (p) {
      var li = el("li", {}, [el("a", { href: p.url, target: "_blank", rel: "noopener", text: "PubMed " + p.pubid })]);
      if (p.source) { li.appendChild(el("span", { class: "tag", text: "question\u2019s own abstract" })); }
      src.appendChild(li);
    });
    col.appendChild(src);
    col.appendChild(el("p", { class: "small", text: r.source_retrieved
      ? "The question\u2019s own abstract was among the retrieved passages."
      : "The question\u2019s own abstract was NOT retrieved, so the answer had to rest on other abstracts." }));

    col.appendChild(el("p", { class: "sub", text: "Cost of this question" }));
    var cost = r.comparisons.toLocaleString("en-US") + " similarity comparisons, " + r.llm_calls + " LLM call.";
    col.appendChild(el("p", { class: "small", text: cost }));
    if (r.tree) {
      col.appendChild(el("p", { class: "small", text: "Tree search ended at " + r.tree.nodes + " node(s) covering " + r.tree.abstracts +
        " abstracts. First node\u2019s MeSH tags: " + r.tree.tags }));
    }
    return col;
  }

  // ---------- draw the chosen question ----------
  function draw() {
    var cols = document.getElementById("cols");
    cols.textContent = "";
    prev.disabled = pos <= 0 || !shown.length;
    next.disabled = pos >= shown.length - 1 || !shown.length;
    if (!shown.length) {
      document.getElementById("qtext").textContent = "No question matches this filter.";
      document.getElementById("gold").textContent = "-";
      document.getElementById("srclink").removeAttribute("href");
      cols.appendChild(el("p", { class: "empty", text: "Choose another filter." }));
      return;
    }
    var i = shown[pos], q = D.questions[i];
    document.getElementById("qtext").textContent = (i + 1) + ". " + q.question;
    document.getElementById("gold").textContent = q.gold;
    document.getElementById("srclink").setAttribute("href", q.url);
    if (window.history && history.replaceState) { history.replaceState(null, "", "#q=" + (i + 1)); }
    D.methods.forEach(function (m) { cols.appendChild(column(m, i)); });
  }

  qsel.addEventListener("change", function () { pos = shown.indexOf(Number(qsel.value)); draw(); });
  filt.addEventListener("change", function () { refreshList(shown[pos]); });
  prev.addEventListener("click", function () { if (pos > 0) { pos--; qsel.value = String(shown[pos]); draw(); } });
  next.addEventListener("click", function () { if (pos < shown.length - 1) { pos++; qsel.value = String(shown[pos]); draw(); } });

  // A link like index.html#q=12 opens question 12 directly.
  var m = /^#q=(\d+)$/.exec(window.location.hash || "");
  var start = m ? Number(m[1]) - 1 : 0;
  refreshList(start >= 0 && start < D.questions.length ? start : 0);
})();
