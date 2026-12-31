(() => {
  "use strict";

  const DATA_URL = document.body.dataset.page === "model"
    ? "../data/results.json"
    : "data/results.json";
  const SVG_NS = "http://www.w3.org/2000/svg";

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = String(text);
    return element;
  }

  function formatNumber(value, digits = 2) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : "—";
  }

  function addText(parent, tag, className, text) {
    const element = document.createElementNS(SVG_NS, tag);
    if (className) element.setAttribute("class", className);
    element.textContent = String(text);
    parent.append(element);
    return element;
  }

  function drawBarChart(container, entries, valueOf, options = {}) {
    container.replaceChildren();
    if (!entries.length) {
      container.append(node("p", "loading", "No result data is available for this chart."));
      return;
    }
    const width = options.width || Math.max(560, entries.length * 130 + 90);
    const height = Math.max(200, entries.length * 43 + 34);
    const left = options.labelWidth || 145;
    const right = width - 58;
    const rowGap = 40;
    const top = 17;
    const chart = document.createElementNS(SVG_NS, "svg");
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.setAttribute("class", "chart");
    chart.setAttribute("aria-hidden", "true");
    const values = entries.map(valueOf).filter(Number.isFinite);
    const max = options.maxValue || Math.max(...values, 0.001) * 1.12;
    const usable = right - left;
    const ticks = 4;
    for (let index = 0; index <= ticks; index += 1) {
      const x = left + (usable * index) / ticks;
      const line = document.createElementNS(SVG_NS, "line");
      line.setAttribute("x1", x);
      line.setAttribute("x2", x);
      line.setAttribute("y1", top);
      line.setAttribute("y2", height - 19);
      line.setAttribute("class", "grid-line");
      chart.append(line);
      addText(chart, "text", "axis-label", formatNumber((max * index) / ticks, 1))
        .setAttribute("x", x);
      chart.lastChild.setAttribute("y", height - 4);
      chart.lastChild.setAttribute("text-anchor", "middle");
    }
    entries.forEach((entry, index) => {
      const value = valueOf(entry);
      const y = top + index * rowGap + 7;
      const label = addText(chart, "text", "bar-label", entry.name);
      label.setAttribute("x", left - 12);
      label.setAttribute("y", y + 11);
      label.setAttribute("text-anchor", "end");
      const bar = document.createElementNS(SVG_NS, "rect");
      bar.setAttribute("x", left);
      bar.setAttribute("y", y);
      bar.setAttribute("width", Math.max(0, usable * (value / max)));
      bar.setAttribute("height", 18);
      bar.setAttribute("rx", 4);
      bar.setAttribute(
        "fill",
        options.highlightName && entry.name === options.highlightName
          ? options.highlightColor || "#c16f45"
          : options.color || "#4d806a",
      );
      chart.append(bar);
      const result = addText(chart, "text", "value-label",
        `${formatNumber(value, options.digits ?? 2)}${options.suffix || ""}`);
      result.setAttribute("x", Math.min(right + 7, left + usable * (value / max) + 8));
      result.setAttribute("y", y + 13);
    });
    container.append(chart);
    if (options.legend) container.append(node("p", "chart-legend", options.legend));
  }

  function renderHome(data) {
    const { experiment, language_models: lm, generators } = data;
    const records = generators.flatMap((model) => model.records);
    const methods = new Set(records.map((record) => record.method));
    document.getElementById("lm-count").textContent = String(lm.length);
    document.getElementById("gen-count").textContent = String(generators.length);
    document.getElementById("record-count").textContent = String(records.length);
    document.getElementById("method-count").textContent = String(methods.size);
    document.getElementById("run-status").textContent =
      experiment.status === "complete" ? "Complete" : String(experiment.status);
    const metadata = [
      experiment.quick_check ? "Quick-check subset" : "Full evaluation",
      experiment.hardware || experiment.device,
      `${experiment.prompts} prompts`,
    ].filter(Boolean);
    document.getElementById("run-meta").textContent = metadata.join(" · ");

    drawBarChart(
      document.getElementById("perplexity-chart"),
      lm.filter((model) => Number.isFinite(Number(model.metrics.perplexity))),
      (model) => Number(model.metrics.perplexity),
      { color: "#315f4c", digits: 2, legend: "Perplexity, exponentiated from pooled token loss. Lower values indicate better next-token prediction." },
    );
    drawBarChart(
      document.getElementById("generation-chart"),
      generators.map((model) => ({
        name: model.name,
        seconds: model.records.reduce((sum, record) => sum + Number(record.seconds || 0), 0) /
          Math.max(model.records.length, 1),
      })),
      (model) => model.seconds,
      { color: "#c27b50", digits: 3, suffix: " s", legend: "Mean seconds per generated response, averaged over this exported run's available generations." },
    );

    const list = document.getElementById("model-list");
    list.replaceChildren();
    data.models.forEach((model) => {
      const link = node("a", "model-card");
      link.href = `models/${model.page_id}.html`;
      link.append(node("span", "model-kind", model.kind === "generator" ? "STORY GENERATION" : "LANGUAGE MODELING"));
      link.append(node("strong", "", model.name));
      link.append(node("small", "", model.model));
      const resultText = model.kind === "generator"
        ? `${model.records.length} generation records`
        : `Perplexity ${formatNumber(model.metrics.perplexity)}`;
      link.append(node("span", "card-result", `${resultText} →`));
      list.append(link);
    });
    if (experiment.quick_check) {
      const notice = node("p", "notice", "This is a quick-check subset for validating the experiment pipeline, not the full evaluation. It includes a small sample of prompts and a shorter generation budget.");
      document.querySelector(".hero").after(notice);
    }
  }

  function metadataEntry(parent, label, value) {
    const wrapper = node("div", "metadata-item");
    wrapper.append(node("dt", "", label), node("dd", "", value ?? "Not specified"));
    parent.append(wrapper);
  }

  function renderModel(model, experiment, data) {
    const content = document.getElementById("model-content");
    content.replaceChildren();
    const profile = node("section", "model-profile");
    const top = node("div", "profile-top");
    const titleBlock = node("div");
    titleBlock.append(node("h1", "", model.name));
    titleBlock.append(node("p", "profile-hub", model.model));
    top.append(titleBlock);
    top.append(node("span", "profile-kind", model.kind === "generator" ? "STORY GENERATION" : "LANGUAGE MODELING"));
    profile.append(top);

    const metadata = node("dl", "metadata-grid");
    metadataEntry(metadata, "Repository", model.model);
    metadataEntry(metadata, "Pinned revision", model.revision);
    metadataEntry(metadata, "Task", model.kind === "generator" ? "Creative story generation" : "Held-out text prediction");
    if (model.kind === "generator") {
      metadataEntry(metadata, "Chat template", model.chat ? "Enabled" : "Disabled");
      metadataEntry(metadata, "Available generations", model.records.length);
      metadataEntry(metadata, "Run status", experiment.status);
      metadataEntry(metadata, "Device", experiment.device);
      metadataEntry(metadata, "Precision", experiment.dtype);
      metadataEntry(metadata, "Generation budget", experiment.max_new_tokens ? `${experiment.max_new_tokens} new tokens` : "Run setting not recorded");
    } else {
      metadataEntry(metadata, "Evaluation status", experiment.status);
      metadataEntry(metadata, "Evaluation device", experiment.device);
      metadataEntry(metadata, "Precision", experiment.dtype);
      metadataEntry(metadata, "Transformers", experiment.transformers);
    }
    profile.append(metadata);
    content.append(profile);

    if (model.kind === "language-model") {
      renderLanguageModelResults(content, model, data.language_models);
    } else {
      renderGenerations(content, model.records);
    }
  }

  function renderLanguageModelResults(content, model, languageModels) {
    const metrics = model.metrics;
    content.append(node("h2", "model-data-heading", "Language modeling results"));
    const strip = node("div", "metric-strip");
    [
      ["Perplexity", formatNumber(metrics.perplexity)],
      ["Token loss", `${formatNumber(metrics.nll_nats_per_token, 3)} nats`],
      ["Scored tokens", metrics.scored_tokens],
      ["Documents", metrics.documents],
    ].forEach(([label, value]) => {
      const item = node("div", "metric-card");
      item.append(node("span", "", label), node("strong", "", value ?? "—"));
      strip.append(item);
    });
    content.append(strip);
    const chart = node("div", "chart-card");
    chart.setAttribute("role", "img");
    chart.setAttribute("aria-label", "Perplexity comparison across all language models");
    drawBarChart(
      chart,
      languageModels.map((entry) => ({
        name: entry.name,
        value: Number(entry.metrics.perplexity),
      })),
      (entry) => entry.value,
      {
        color: "#9bb6a5",
        highlightName: model.name,
        highlightColor: "#c16f45",
        digits: 2,
        legend: "Pooled held-out token perplexity across language models. The current model is highlighted; lower is better.",
      },
    );
    content.append(chart);
  }

  function countWords(text) {
    return (String(text).toLowerCase().match(/\b[\p{L}\p{N}_]+(?:['’][\p{L}\p{N}_]+)*\b/gu) || []).length;
  }

  function repetitionRate(text) {
    const tokens = String(text).toLowerCase().match(/\b[\p{L}\p{N}_]+(?:['’][\p{L}\p{N}_]+)*\b/gu) || [];
    if (tokens.length < 3) return 0;
    const trigrams = [];
    for (let index = 0; index <= tokens.length - 3; index += 1) {
      trigrams.push(tokens.slice(index, index + 3).join(" "));
    }
    return 1 - new Set(trigrams).size / trigrams.length;
  }

  function summarizeStrategies(records) {
    const grouped = new Map();
    records.forEach((record) => {
      if (!grouped.has(record.method)) grouped.set(record.method, []);
      grouped.get(record.method).push(record);
    });
    return [...grouped.entries()].map(([name, methodRecords]) => ({
      name,
      seconds: methodRecords.reduce((sum, record) => sum + Number(record.seconds || 0), 0) /
        Math.max(methodRecords.length, 1),
      words: methodRecords.reduce((sum, record) => sum + countWords(record.continuation), 0) /
        Math.max(methodRecords.length, 1),
      repetition: methodRecords.reduce((sum, record) => sum + repetitionRate(record.continuation), 0) /
        Math.max(methodRecords.length, 1),
      hitLimit: methodRecords.filter((record) => record.hit_limit).length /
        Math.max(methodRecords.length, 1),
      records: methodRecords.length,
    })).sort((first, second) => first.name.localeCompare(second.name));
  }

  function appendStrategyCharts(content, records) {
    const summaries = summarizeStrategies(records);
    const chartDefinitions = [
      { key: "seconds", title: "Generation time", suffix: " s", color: "#c16f50", digits: 3 },
      { key: "words", title: "Continuation length", suffix: " words", color: "#4d806a", digits: 1 },
      { key: "repetition", title: "Repeated trigrams", suffix: "", color: "#81709a", digits: 3 },
      { key: "hitLimit", title: "Reached token budget", suffix: "%", color: "#b18a4d", digits: 0, percent: true },
    ];
    content.append(node("h3", "chart-section-title", "Strategy comparison"));
    content.append(node(
      "p",
      "chart-section-copy",
      "Averages over the records in this run. Quick-check data uses fewer prompts and a shorter token budget.",
    ));
    const grid = node("div", "strategy-chart-grid");
    chartDefinitions.forEach((definition) => {
      const card = node("section", "chart-card strategy-chart");
      card.append(node("h4", "", definition.title));
      const chart = node("div", "chart-inner");
      chart.setAttribute("role", "img");
      chart.setAttribute("aria-label", `${definition.title} by decoding strategy`);
      drawBarChart(
        chart,
        summaries.map((summary) => ({
          name: summary.name,
          value: definition.percent ? summary[definition.key] * 100 : summary[definition.key],
        })),
        (entry) => entry.value,
        {
          color: definition.color,
          digits: definition.digits,
          suffix: definition.suffix,
          maxValue: definition.percent ? 100 : undefined,
          width: 460,
          labelWidth: 105,
        },
      );
      card.append(chart);
      grid.append(card);
    });
    content.append(grid);
  }

  function renderGenerations(content, records) {
    content.append(node("h2", "model-data-heading", "Prompt & response archive"));
    if (!records.length) {
      content.append(node("p", "loading", "No generation records were exported for this model."));
      return;
    }
    appendStrategyCharts(content, records);
    const tools = node("div", "generation-tools");
    const label = node("label", "", "Filter by strategy");
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Filter generation records by strategy");
    const allOption = document.createElement("option");
    allOption.value = "all";
    allOption.textContent = "All strategies";
    select.append(allOption);
    [...new Set(records.map((record) => record.method))].sort().forEach((method) => {
      const option = document.createElement("option");
      option.value = method;
      option.textContent = method;
      select.append(option);
    });
    label.append(select);
    const count = node("span", "record-count-label", `${records.length} generations`);
    tools.append(label, count);
    content.append(tools);
    const list = node("div", "conversation-list");
    content.append(list);

    const updateRecords = () => {
      const filtered = select.value === "all" ? records : records.filter((record) => record.method === select.value);
      count.textContent = `${filtered.length} generation${filtered.length === 1 ? "" : "s"}`;
      list.replaceChildren();
      filtered.forEach((record, index) => list.append(renderConversation(record, index)));
    };
    select.addEventListener("change", updateRecords);
    updateRecords();
  }

  function displayValue(value) {
    if (value === null || value === undefined) return "—";
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
  }

  function renderConversation(record, index) {
    const card = node("article", "conversation");
    const head = node("div", "conversation-head");
    head.append(node("span", "conversation-title", `RESPONSE ${String(index + 1).padStart(2, "0")} · ${record.id}`));
    head.append(node("span", "method-pill", `${record.method} · seed ${record.seed}`));
    card.append(head);
    const prompt = node("div", "chat-row");
    prompt.append(node("span", "chat-avatar", "U"));
    const promptBody = node("div");
    promptBody.append(node("span", "chat-role", "Prompt"));
    promptBody.append(node("p", "chat-text", record.prompt));
    prompt.append(promptBody);
    card.append(prompt);
    const answer = node("div", "chat-row answer");
    answer.append(node("span", "chat-avatar", "AI"));
    const answerBody = node("div");
    answerBody.append(node("span", "chat-role", "Model response"));
    answerBody.append(node("p", "chat-text", record.continuation));
    answer.append(answerBody);
    card.append(answer);

    const details = node("div", "record-details");
    details.hidden = true;
    const definitionList = node("dl");
    Object.entries(record).filter(([key]) => !["prompt", "continuation"].includes(key)).forEach(([key, value]) => {
      metadataEntry(definitionList, key.replaceAll("_", " "), displayValue(value));
    });
    details.append(definitionList);
    const toggle = node("button", "detail-toggle", "Show generation details");
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", "false");
    toggle.addEventListener("click", () => {
      details.hidden = !details.hidden;
      toggle.textContent = details.hidden ? "Show generation details" : "Hide generation details";
      toggle.setAttribute("aria-expanded", String(!details.hidden));
    });
    card.append(toggle, details);
    return card;
  }

  async function load() {
    try {
      const response = await fetch(DATA_URL);
      if (!response.ok) throw new Error(`Could not load results.json (${response.status})`);
      const data = await response.json();
      if (data.schema_version !== 1) throw new Error("Unsupported results data version");
      if (document.body.dataset.page === "model") {
        const model = data.models.find((entry) => entry.page_id === document.body.dataset.modelId);
        if (!model) throw new Error("This model is not present in the exported results.");
        renderModel(model, data.experiment, data);
      } else {
        renderHome(data);
      }
    } catch (error) {
      const target = document.body.dataset.page === "model"
        ? document.getElementById("model-content")
        : document.getElementById("load-error");
      target.hidden = false;
      target.textContent = `Unable to load website data. Serve the website over HTTP and run the exporter first. (${error.message})`;
    }
  }

  load();
})();
