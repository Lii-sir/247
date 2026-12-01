(function () {
  "use strict";

  const report = JSON.parse(document.getElementById("report-data").textContent);
  const workflow = report.mode === "workflow";
  let data = workflow ? report.boards[0] || {} : report;
  const state = {
    selected: Number(data.pieces?.[0]?.piece_id || 1),
    showMasks: true,
    alignmentAlpha: .5, alignmentMode: "blend", alignmentMapped: true, alignmentProjected: false,
    showBending: true,
    showRois: true,
    showPoints: true,
    showLabels: true,
    highlight: null,
    showSilverBoundary: true,
    calibrationActive: false,
    calibrationPoints: Array.isArray(data.calibration?.template_points)
      ? data.calibration.template_points.map((point) => [Number(point[0]), Number(point[1])]) : [],
    views: {
      "canvas2d": { scale: 1, x: 0, y: 0, fitted: false, drag: null },
      "canvas3d": { scale: 1, x: 0, y: 0, fitted: false, drag: null },
      "canvasAlignment": { scale: 1, x: 0, y: 0, fitted: false, drag: null },
    },
  };

  const $ = (id) => document.getElementById(id);
  const pieces = () => data.pieces || [];
  const selectedPiece = () => pieces().find((piece) => Number(piece.piece_id) === state.selected) || pieces()[0] || null;
  const number = (value, digits = 2) => value == null || typeof value === "boolean" || value === "" || !Number.isFinite(Number(value)) ? "—" : Number(value).toFixed(digits);
  const statusText = (value) => value === true ? "OK" : value === false ? "NG" : "未提供";
  const statusClass = (value) => value === true ? "status-ok" : value === false ? "status-ng" : "status-unknown";
  const result2dOfPiece = (piece) => piece?.results_2d || {};
  const hasStage = (piece, stage) => !workflow || piece?.workflow_stages?.[stage]?.status === "done";
  const skippedReasons = {missing_2d_result:"缺少或已过期的 2D 结果",
    no_2d_result:"2D 无有效掩码", "2d_ng":"2D 已判为 NG", no_3d_checks:"未启用 3D 检测项"};
  const classColor = (name) => {
    const key = String(name || "").toLowerCase();
    if (key === "chip") return "#87abff";
    if (key === "wire") return "#4ed3ca";
    if (key === "thin") return "#f4cb76";
    if (key === "bond") return "#ffa588";
    if (key === "silver") return "#c291e9";
    return "#a7b5c7";
  };

  // Prefer all immediate 2D measurements; enrich them with matching heights.
  // Joint measurements alone omit wires without a height region.
  function wireMeasurements(piece) {
    const two = result2dOfPiece(piece);
    const merged = new Map();
    for (const item of piece?.wire_measurements || []) merged.set(Number(item.instance_id), { ...item });
    for (const source of [two.wire_bending_2d?.measurements, two.wire_measurements]) {
      for (const item of source || []) {
        const id = Number(item.instance_id);
        merged.set(id, { ...merged.get(id), ...item });
      }
    }
    for (const item of two.instances || []) {
      if (!["wire", "thin"].includes(String(item.class_name).toLowerCase())) continue;
      const id = Number(item.instance_id);
      if (!merged.has(id)) merged.set(id, { ...item });
    }
    return [...merged.values()];
  }

  function bendingView(bend) {
    if (!bend) return { text: "未提供", ok: null, color: "#97a6ba", reason: "未返回弯曲测量", ratio: "—" };
    if (bend.status === "outside_rois") return { text: "ROI 外", ok: null, color: "#97a6ba", reason: "不参与弯曲判定", ratio: "—" };
    const reasons = { empty_mask: "掩码清理失败", insufficient_intersections: "交点不足",
      ambiguous_intersections: "交点存在歧义", degenerate_shape: "评估形状退化",
      bending_out_of_range: "覆盖率低于阈值", ok: "覆盖率达标" };
    const valid = bend.is_valid !== false;
    const ok = valid ? bend.is_ok : false;
    return { text: valid ? statusText(ok) : "NG · 无效", ok,
      color: ok === true ? "#65d8b1" : ok === false ? "#ff6b7a" : "#97a6ba",
      reason: reasons[bend.status] || (valid ? "—" : "测量无效"),
      ratio: valid && bend.mask_ratio != null && Number.isFinite(Number(bend.mask_ratio)) ? `${number(bend.mask_ratio * 100, 1)}%` : "—" };
  }

  function focusWire(piece, item) {
    state.highlight = { id: Number(item.instance_id), kind: "wire" };
    const kind = hasStage(piece, "2d") ? "2d" : "3d";
    const canvas = $("canvas"+kind);
    const bounds = (kind==="2d"?item.mask_2d:item.mask_3d_local)?.bounding_box;
    if (bounds?.length === 4 && (kind==="3d" || piece?.overlay_2d_valid !== false)) {
      const [x1, y1, x2, y2] = bounds.map(Number);
      const rect = canvas.getBoundingClientRect();
      const scale = Math.max(.005, Math.min(rect.width / Math.max(x2-x1+160, 1), rect.height / Math.max(y2-y1+160, 1), 4));
      Object.assign(state.views[canvas.id], { scale, x: rect.width/2-(x1+x2)*scale/2,
        y: rect.height/2-(y1+y2)*scale/2, fitted: true });
    }
    renderAll();
    canvas.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function drawBending(ctx, piece) {
    const labels = [];
    for (const item of wireMeasurements(piece)) {
      const view = bendingView(item.bending_2d);
      const selected = state.highlight?.kind === "wire" && state.highlight.id === Number(item.instance_id);
      drawGeometry(ctx, item.mask_2d, view.color, selected);
      if (item.bending_2d?.is_valid !== false) {
        polygon(ctx, item.bending_2d?.rectangle, view.color, selected ? 4 : 2.8, selected);
      }
      const bounds = item.mask_2d?.bounding_box;
      const anchor = bounds?.length ? bounds : item.bending_2d?.rectangle?.[0];
      if (anchor) labels.push({ x: Number(anchor[0]), y: Number(anchor[1]), color: view.color,
        text: `${item.class_name || "wire"} #${item.instance_id} ${view.text}${view.ratio !== "—" ? ` · ${view.ratio}` : ""}` });
    }
    // Separate nearby labels while keeping leader lines attached to each wire.
    const occupied = [];
    const scale = ctx.viewerScale || 1;
    for (const label of labels.sort((a, b) => a.y-b.y || a.x-b.x)) {
      const x = label.x;
      let y = label.y;
      ctx.save(); ctx.font = "12px Segoe UI, Microsoft YaHei, sans-serif";
      const width = (ctx.measureText(label.text).width + 8) / scale;
      ctx.restore();
      while (occupied.some((box) => x < box.x+box.w && x+width > box.x && y-15/scale < box.y+3/scale && y+3/scale > box.y-15/scale)) y += 21/scale;
      occupied.push({ x, y, w: width });
      if (state.showLabels && y !== label.y) {
        ctx.beginPath(); ctx.moveTo(label.x, label.y); ctx.lineTo(x, y);
        ctx.strokeStyle = label.color; ctx.lineWidth = 1/scale; ctx.stroke();
      }
      drawText(ctx, x, y, label.text, label.color);
    }
    for (const roi of piece?.wire_roi_checks || result2dOfPiece(piece).wire_bending_2d?.roi_checks || []) {
      if (roi.status !== "wire_missing") continue;
      box(ctx, roi.box, "#ff6b7a", 3);
      drawText(ctx, roi.box?.[0] || 0, roi.box?.[1] || 0, `ROI #${roi.roi_id} NG · 缺线`, "#ff6b7a");
    }
  }

  function setText(id, value, className) {
    const node = $(id);
    node.textContent = value;
    node.className = className || "";
  }

  function updateOverview() {
    const response = data.response || {};
    const boardResult = response.results_board || {};
    const piece = selectedPiece();
    setText("report-title", report.title || "检测结果复核");
    setText("board-id", String(data.board_id || "未提供板号"));
    setText("service-status", statusText(response.ok), statusClass(response.ok));
    const verdict = workflow ? piece?.is_ok :
      (boardResult.is_ok ?? response.results_2d?.is_ok ?? response.results_3d?.is_ok);
    $("verdict-label").textContent = workflow ? "当前片结论" : response.results_board ? "算法整板结论" : "当前响应结论";
    setText("board-status", statusText(verdict), statusClass(verdict));
    const registration = workflow ? piece?.registration?.is_valid : boardResult.registration_ok;
    const registrationDisabled = workflow ? piece?.registration?.status === "disabled"
      : pieces().length > 0 && pieces().every((item) => item.registration?.status === "disabled");
    setText("registration-status", registrationDisabled ? "未启用" : statusText(registration),
      statusClass(registrationDisabled ? null : registration));
    if (workflow) {
      setText("elapsed-label", "流程总耗时");
      $("elapsed-label").title = "从该流程第一条检测请求发出到最后一条结束";
      const elapsed = report.response?.total_wall_ms;
      setText("elapsed", Number.isFinite(elapsed) ? `${number(elapsed / 1000, 2)} 秒` : "—");
    } else {
      setText("elapsed", response.elapsed_ms == null ? "—" : `${number(response.elapsed_ms, 1)} ms`);
    }
    $("piece-count").textContent = `${pieces().length} 片 · 点击片号查看细节`;
    const warningText = [workflow && report.response?.error, ...(data.warnings || [])].filter(Boolean).join("\n");
    const notice = $("notice");
    notice.hidden = !warningText;
    notice.textContent = warningText;
    const error = $("error");
    error.hidden = !!response.ok || !response.error;
    error.textContent = response.error ? `${response.error}${response.message ? `\n${response.message}` : ""}` : "";
  }

  function renderTimeline() {
    const entries = Array.isArray(data.timeline) ? data.timeline.filter((x) => x && Number.isFinite(Number(x.sent_ms)) && Number.isFinite(Number(x.received_ms))) : [];
    const section = $("timeline-section");
    section.hidden = entries.length === 0;
    if (!entries.length) return;
    const root = $("request-timeline"); root.replaceChildren();
    const first = Math.min(...entries.map((x) => Number(x.sent_ms)));
    const last = Math.max(...entries.map((x) => Number(x.received_ms)));
    const span = Math.max(last - first, 1);
    for (const item of entries.sort((a, b) => Number(a.sent_ms) - Number(b.sent_ms))) {
      const row = document.createElement("div"); row.className = "timeline-row";
      const label = document.createElement("span");
      const isDepth = item.cmd === "detect_3d_board" || item.cmd === "detect_3d_piece";
      label.textContent = item.cmd === "detect_3d_board" ? "3D 整板" : `${isDepth ? "3D" : "2D"} #${item.piece_id ?? "?"}`;
      const track = document.createElement("div"); track.className = "timeline-track";
      const bar = document.createElement("div");
      bar.className = `timeline-bar ${isDepth ? "timeline-3d" : "timeline-2d"}${item.ok ? "" : " timeline-failed"}`;
      bar.style.left = `${Math.max(0, (Number(item.sent_ms) - first) / span * 100)}%`;
      bar.style.width = `${Math.max(0.3, (Number(item.received_ms) - Number(item.sent_ms)) / span * 100)}%`;
      bar.title = `${label.textContent}: 发出 ${number(Number(item.sent_ms) - first, 1)} ms · 响应 ${number(Number(item.received_ms) - first, 1)} ms · 用时 ${number(item.duration_ms, 1)} ms · ${statusText(item.ok)}`;
      track.appendChild(bar);
      const elapsed = document.createElement("span"); elapsed.className = item.ok ? "muted" : "status-ng";
      elapsed.textContent = `${number(item.duration_ms, 0)} ms ${item.ok ? "" : "失败"}`;
      row.append(label, track, elapsed); root.appendChild(row);
    }
  }

  function renderPieceButtons() {
    const root = $("pieces");
    root.replaceChildren();
    for (const piece of pieces()) {
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("aria-current", String(Number(piece.piece_id) === state.selected));
      const id = document.createElement("strong"); id.textContent = `#${piece.piece_id}`;
      const verdict = document.createElement("span"); verdict.className = statusClass(piece.is_ok); verdict.textContent = statusText(piece.is_ok);
      const score = document.createElement("span");
      if(workflow){
        score.textContent = ["2d","3d"].filter(stage=>piece.workflow_stages?.[stage]).map(stage=>{
          const result=piece.workflow_stages[stage];
          return stage.toUpperCase()+(result.status==="done"?"":result.status==="skipped"?" 跳过":" 失败");
        }).join(" · ");
      }else score.textContent = `配准 ${number(piece.registration?.score, 3)}`;
      button.append(id, verdict, score);
      button.addEventListener("click", () => {
        state.selected = Number(piece.piece_id);
        state.highlight = null;
        state.views.canvas2d.fitted = false;
        state.views.canvas3d.fitted = false; state.views.canvasAlignment.fitted = false;
        renderAll();
      });
      root.appendChild(button);
    }
  }

  function bindWorkflowBoards(){
    if(!workflow)return;
    const selector=$("workflow-board");
    $("workflow-board-field").hidden=report.boards.length<2;
    for(const board of report.boards){
      const option=document.createElement("option");
      option.value=String(board.board_id);option.textContent=String(board.board_id);
      selector.append(option);
    }
    selector.addEventListener("change",()=>{
      const board=report.boards.find(item=>String(item.board_id)===selector.value);
      if(!board)return;
      data=board;state.selected=Number(pieces()[0]?.piece_id||1);state.highlight=null;
      for(const view of Object.values(state.views))view.fitted=false;
      renderAll();
    });
  }

  function polygon(ctx, contour, color, lineWidth = 1.6, fill = false) {
    if (!Array.isArray(contour) || contour.length < 2) return;
    ctx.beginPath();
    contour.forEach((point, index) => {
      const x = Number(point?.[0]), y = Number(point?.[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth / (ctx.viewerScale || 1);
    ctx.stroke();
    if (fill) {
      ctx.fillStyle = `${color}26`;
      ctx.fill();
    }
  }

  function box(ctx, values, color, lineWidth = 1.4) {
    if (!Array.isArray(values) || values.length < 4) return;
    const [x1, y1, x2, y2] = values.map(Number);
    if (![x1, y1, x2, y2].every(Number.isFinite)) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth / (ctx.viewerScale || 1);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  }

  function drawGeometry(ctx, geometry, color, selected = false) {
    if (!geometry) return;
    const contours = geometry.contours || [];
    contours.forEach((contour) => polygon(ctx, contour, color, selected ? 3 : 1.5, selected));
    if (!contours.length) box(ctx, geometry.bounding_box, color, selected ? 3 : 1.5);
  }

  function drawText(ctx, x, y, text, color) {
    if (!state.showLabels) return;
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(1 / (ctx.viewerScale || 1), 1 / (ctx.viewerScale || 1));
    ctx.font = "12px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.fillStyle = "rgba(6, 10, 16, .82)";
    const width = ctx.measureText(text).width + 8;
    ctx.fillRect(0, -15, width, 18);
    ctx.fillStyle = color;
    ctx.fillText(text, 4, -2);
    ctx.restore();
  }

  function alignmentMatrix(piece) {
    let raw = piece.registration?.homography_2d_to_3d || piece.registration?.matrix_2d_to_3d;
    if (!Array.isArray(raw) || ![2,3].includes(raw.length) || raw.some(row=>!Array.isArray(row)||row.length!==3)) return null;
    raw = raw.map(row=>row.map(Number));
    if (raw.length===2) raw.push([0,0,1]);
    if (!raw.flat().every(Number.isFinite) || Math.abs(raw[2][2])<1e-12 || Math.abs(raw[2][0])+Math.abs(raw[2][1])>1e-12) return null;
    const h=raw.map(row=>row.map(v=>v/raw[2][2]));
    return Math.abs(h[0][0]*h[1][1]-h[0][1]*h[1][0])>1e-12 ? h : null;
  }

  function alignmentImage(asset, piece) {
    if (!asset?._alignmentImage) {
      asset._alignmentImage = new Image();
      asset._alignmentImage.onload = () => { if(selectedPiece()===piece) renderAlignment(piece); };
      asset._alignmentImage.onerror = () => { asset._alignmentError=true; if(selectedPiece()===piece) renderAlignment(piece); };
      asset._alignmentImage.src = asset.url;
    }
    return asset._alignmentImage.complete&&!asset._alignmentError ? asset._alignmentImage : null;
  }

  function renderAlignment(piece) {
    if(!piece||!hasStage(piece,"2d")||!hasStage(piece,"3d")){$("alignment-section").hidden=true;return;}
    $("alignment-section").hidden=!piece.registration;
    if (!piece.registration) return;
    const h=alignmentMatrix(piece),source=piece.preview_2d,depth=piece.preview_3d;
    const canvas=$("canvasAlignment"),ctx=canvas.getContext("2d"),rect=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
    canvas.width=Math.max(1,Math.round(rect.width*dpr));canvas.height=Math.max(1,Math.round(rect.height*dpr));
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle="#070c13";ctx.fillRect(0,0,rect.width,rect.height);
    $("alignment-info").textContent=depth?`${depth.width} × ${depth.height} · 片 ${piece.piece_id}`:"未加载深度片";
    if (!h||!source?.url||!depth?.url||piece.overlay_2d_valid===false) {
      $("alignment-note").textContent=!h?"未提供有效仿射矩阵；历史透视结果不在此视图近似展示。":piece.overlay_2d_valid===false?"2D原图尺寸与检测结果不一致，已停用对齐预览。":"缺少2D原图或3D深度预览，无法显示叠加。";
      return;
    }
    const view=state.views.canvasAlignment,w=Number(depth.width),height=Number(depth.height);
    if(!view.fitted){view.scale=Math.max(.005,Math.min((rect.width-28)/w,(rect.height-28)/height,4));view.x=(rect.width-w*view.scale)/2;view.y=(rect.height-height*view.scale)/2;view.fitted=true;}
    ctx.save();ctx.translate(view.x,view.y);ctx.scale(view.scale,view.scale);ctx.viewerScale=view.scale;
    ctx.beginPath();ctx.rect(0,0,w,height);ctx.clip();
    const base=alignmentImage(depth,piece),photo=alignmentImage(source,piece);
    if(base)ctx.drawImage(base,0,0,w,height);
    if(photo){
      ctx.save();
      if(state.alignmentMode==="wipe"){ctx.beginPath();ctx.rect(0,0,w*state.alignmentAlpha,height);ctx.clip();}
      else ctx.globalAlpha=state.alignmentAlpha;
      // Full 2D image coordinates -> local depth piece. No crop/board offset.
      ctx.transform(h[0][0],h[1][0],h[0][1],h[1][1],h[0][2],h[1][2]);
      ctx.drawImage(photo,0,0,Number(source.width),Number(source.height));ctx.restore();
    }
    for(const item of piece.masks||[]){
      const selected=Number(item.instance_id)===state.highlight?.id;
      if(state.alignmentMapped){ctx.setLineDash([]);drawGeometry(ctx,item.mask_3d_local,"#4ed3ca",selected);}
      if(state.alignmentProjected){
        ctx.setLineDash([6/view.scale,4/view.scale]);
        for(const contour of item.mask_2d?.contours||[]){
          const points=contour.map(([x,y])=>[h[0][0]*x+h[0][1]*y+h[0][2],h[1][0]*x+h[1][1]*y+h[1][2]]);
          polygon(ctx,points,"#e3a6ff",selected?3:1.5);
        }
      }
      const bounds=item.mask_3d_local?.bounding_box;
      if(bounds&&(state.alignmentMapped||state.alignmentProjected))drawText(ctx,bounds[0],bounds[1],`${item.class_name||"instance"} #${item.instance_id}`,"#e7edf7");
    }
    ctx.setLineDash([]);ctx.restore();
    const space=["pitch_corrected_board_3d","pitch_corrected_piece_3d"].includes(piece.depth_coordinate_space)?"Pitch补偿后的深度片":"输入深度片";
    $("alignment-note").textContent=(piece.registration.is_valid===false?"配准标记无效，以下仅展示该矩阵的投影。 ":"")+`2D原图按本次实际矩阵投影到${space}；不重新优化，不重复添加裁剪偏移或整板起始行。`+(source._alignmentError||depth._alignmentError?" 预览图加载失败，请重新生成报告。":"");
  }

  function renderCanvas(canvas, piece, kind) {
    const ctx = canvas.getContext("2d");
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    ctx.fillStyle = "#070c13";
    ctx.fillRect(0, 0, rect.width, rect.height);

    const view = state.views[canvas.id];
    const preview = kind === "2d" ? piece?.preview_2d : piece?.preview_3d;
    const crop = piece?.crop_2d || result2dOfPiece(piece).crop_box || [];
    const fallbackWidth = kind === "2d" ? (piece?.image_2d_size?.[0] || crop[2] || 1600) : 1600;
    const fallbackHeight = kind === "2d" ? (piece?.image_2d_size?.[1] || crop[3] || 1000) : (piece?.depth_end_row && piece?.depth_start_row != null ? piece.depth_end_row - piece.depth_start_row : 1000);
    const sourceWidth = Number(preview?.width || fallbackWidth);
    const sourceHeight = Number(preview?.height || fallbackHeight);
    if (!view.fitted) {
      view.scale = Math.min((rect.width - 28) / sourceWidth, (rect.height - 28) / sourceHeight);
      view.scale = Math.max(0.005, Math.min(view.scale, 4));
      view.x = (rect.width - sourceWidth * view.scale) / 2;
      view.y = (rect.height - sourceHeight * view.scale) / 2;
      view.fitted = true;
    }
    ctx.save();
    ctx.translate(view.x, view.y);
    ctx.scale(view.scale, view.scale);
    ctx.viewerScale = view.scale;
    if (preview?.url) {
      if (!preview._image) {
        preview._image = new Image();
        preview._image.onload = () => { if (selectedPiece() === piece) renderCanvas(canvas, piece, kind); };
        preview._image.src = preview.url;
      }
      if (preview._image.complete) ctx.drawImage(preview._image, 0, 0, sourceWidth, sourceHeight);
    } else {
      ctx.strokeStyle = "#2a374a";
      ctx.strokeRect(0, 0, sourceWidth, sourceHeight);
      ctx.fillStyle = "#97a6ba";
      drawText(ctx, 18, 28, kind === "2d" ? "未加载 2D 原图，仅显示结果轮廓" : "未加载 3D 深度图，仅显示结果轮廓", "#97a6ba");
    }
    const masks = Array.isArray(piece?.masks) ? piece.masks : [];
    const instances = Array.isArray(result2dOfPiece(piece)?.instances) ? result2dOfPiece(piece).instances : [];
    const allMasks = workflow && kind === "2d" ? instances : masks.length ? masks : instances;
    const canOverlay = kind !== "2d" || piece?.overlay_2d_valid !== false;
    if (state.showMasks && canOverlay) {
      for (const item of allMasks) {
        const name = item.class_name || "instance";
        const id = Number(item.instance_id);
        const selected = state.highlight && state.highlight.id === id &&
          (state.highlight.kind === "mask" ||
            (state.highlight.kind === "wire" && ["wire", "thin"].includes(String(name).toLowerCase())) ||
            (state.highlight.kind === "solder" && ["thin", "bond"].includes(String(name).toLowerCase())));
        const color = classColor(name);
        drawGeometry(ctx, kind === "2d" ? item.mask_2d : item.mask_3d_local, color, selected);
        const geometry = kind === "2d" ? item.mask_2d : item.mask_3d_local;
        const point = geometry?.bounding_box;
        if (point && !(kind === "2d" && state.showBending && ["wire", "thin"].includes(String(name).toLowerCase()))) drawText(ctx, point[0], point[1], `${name} #${id}`, color);
      }
    }
    if (kind === "2d" && state.showRois && canOverlay) {
      box(ctx, crop, "#79b3fb", 1.5);
      const origin = crop.length ? crop : [0, 0];
      for (const roi of piece.wire_rois_2d || result2dOfPiece(piece).wire_rois_2d || []) {
        if (roi.length >= 4) box(ctx, [roi[0] + origin[0], roi[1] + origin[1], roi[2] + origin[0], roi[3] + origin[1]], "#65d8b1", 1.4);
      }
      const circle = result2dOfPiece(piece).circle;
      if (circle) {
        ctx.strokeStyle = "#f4cb76";
        ctx.lineWidth = 1.5 / view.scale;
        ctx.beginPath(); ctx.arc(Number(circle.x), Number(circle.y), Number(circle.radius), 0, Math.PI * 2); ctx.stroke();
      }
      const platform = piece?.reference_planes?.platform_roi;
      for (const values of platform?.boxes_2d || []) box(ctx, values, "#79b3fb", 1.5);
      const anomaly = piece?.chip_anomaly_2d || result2dOfPiece(piece).chip_anomaly_2d;
      for (const chip of anomaly?.chips || []) {
        for (const region of chip.anomaly_boxes || []) polygon(ctx, region.image_polygon, "#ff8d91", 2, true);
      }
    }
    if (kind === "2d" && canOverlay) {
      const overflow = result2dOfPiece(piece).silver_overflow_2d || piece?.silver_overflow_2d;
      const boundary = overflow?.boundary;
      if (state.showSilverBoundary && boundary) {
        const cropOffset = boundary.coordinate_system === "crop" ? (crop.length ? crop : [0, 0]) : [0, 0];
        for (const allowed of boundary.allowed_boxes || []) {
          const [x1, y1, x2, y2] = allowed;
          box(ctx, [x1 + cropOffset[0], y1 + cropOffset[1], x2 + cropOffset[0], y2 + cropOffset[1]], "#ffe05a", 3);
          drawText(ctx, x1 + cropOffset[0], y1 + cropOffset[1], `silver allowed boundary · ${boundary.outward_length_px ?? "—"} px`, "#ffe05a");
        }
        const points = (boundary.points || []).map((point) => [Number(point[0]) + cropOffset[0], Number(point[1]) + cropOffset[1]]);
        if (points.length >= 3) {
          if (boundary.mode === "line") {
            ctx.beginPath(); ctx.moveTo(points[0][0], points[0][1]); ctx.lineTo(points[1][0], points[1][1]);
            ctx.strokeStyle = "#ffe05a"; ctx.lineWidth = 3 / view.scale; ctx.stroke();
            ctx.fillStyle = "#65d8b1"; ctx.beginPath(); ctx.arc(points[2][0], points[2][1], 5 / view.scale, 0, Math.PI * 2); ctx.fill();
          } else {
            polygon(ctx, points, "#ffe05a", 3.5, false);
          }
          points.forEach((point, index) => {
            ctx.fillStyle = "#ffe05a"; ctx.strokeStyle = "#101722"; ctx.lineWidth = 1.5 / view.scale;
            ctx.beginPath(); ctx.arc(point[0], point[1], 4.5 / view.scale, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
            drawText(ctx, point[0] + 5 / view.scale, point[1] - 5 / view.scale, `B${index + 1}`, "#ffe05a");
          });
          const registration = overflow?.registration;
          if (registration) {
            const text = registration.fallback_used
              ? "silver boundary · fallback: original template points"
              : registration.status === "ok"
              ? registration.method === "roi_inset"
                ? "ROI 内缩边界"
                : registration.method === "sift_ransac"
                ? `silver boundary · SIFT ${registration.inliers ?? "—"}/${registration.matches ?? "—"} inliers · err ${number(registration.reprojection_error_px, 1)} px`
                : "silver boundary · calibrated points"
              : `silver boundary · ${registration.status}: ${registration.message || "mapping failed"}`;
            drawText(ctx, points[0][0], points[0][1] - 18 / view.scale, text,
              registration.fallback_used || registration.status === "ok" ? "#ffe05a" : "#ff8d91");
          }
        }
      }
      for (const region of (state.showRois ? overflow?.measurement?.regions : []) || []) {
        box(ctx, region.box_xyxy, "#ff4d5f", 3);
        drawText(ctx, region.box_xyxy?.[0] || 0, region.box_xyxy?.[1] || 0, `silver overflow ${number(region.area_px, 0)} px`, "#ff4d5f");
      }
      for (const contour of (state.showRois ? overflow?.measurement?.defect_contours : []) || []) polygon(ctx, contour, "#ff4d5f", 2.5, true);
      if (state.calibrationPoints.length && data.calibration?.enabled) {
        const points = state.calibrationPoints;
        if (points.length >= 2) polygon(ctx, points, "#ffe05a", 3.5, false);
        points.forEach((point, index) => {
          ctx.fillStyle = "#ffe05a"; ctx.strokeStyle = "#101722"; ctx.lineWidth = 1.5 / view.scale;
          ctx.beginPath(); ctx.arc(point[0], point[1], 5 / view.scale, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
          drawText(ctx, point[0] + 6 / view.scale, point[1] - 6 / view.scale, `P${index + 1}`, "#ffe05a");
        });
      }
    }
    if (kind === "2d" && canOverlay && state.showBending) drawBending(ctx, piece);
    if (kind === "3d" && state.showRois) {
      const platform = piece?.reference_planes?.platform_roi;
      for (const contour of platform?.polygons_3d_local || []) polygon(ctx, contour, "#79b3fb", 1.5);
    }
    if (kind === "3d" && state.showPoints) {
      const points = [];
      const appendHeightPoint = (height, label) => {
        if (!height?.point) return;
        const space = height.point_coordinate_space || piece.height_point_coordinate_space;
        const originRow = Number(piece.depth_origin_row ?? piece.depth_start_row ?? 0);
        const y = Number(height.point.y) - (["board_3d", "pitch_corrected_board_3d"].includes(space) ? originRow : 0);
        points.push({ ...height.point, y, label, ok: height.is_ok });
      };
      (piece.wire_measurements || []).forEach((item) => appendHeightPoint(item.height_3d, `wire #${item.instance_id}`));
      (piece.solder_measurements || []).forEach((item) => appendHeightPoint(item.height_3d, `solder ${item.endpoint}`));
      (piece.points || []).forEach((item, index) => points.push({ x: item.x, y: item.y, label: `point #${index + 1} ${number(item.height_diff_mm, 3)} mm`, ok: null }));
      for (const point of points) {
        const color = point.ok === true ? "#65d8b1" : point.ok === false ? "#ff8d91" : "#f4cb76";
        ctx.fillStyle = color;
        ctx.beginPath(); ctx.arc(Number(point.x), Number(point.y), 5 / Math.max(view.scale, 0.25), 0, Math.PI * 2); ctx.fill();
        drawText(ctx, Number(point.x) + 7, Number(point.y), point.label, color);
      }
    }
    ctx.restore();
  }

  function renderChecks(piece) {
    const root = $("checks");
    root.replaceChildren();
    const two = result2dOfPiece(piece);
    const checkValue = (item) => item?.status === "disabled" ? "未启用"
      : item?.status === "skipped" ? "跳过" : item?.is_ok;
    const heights = piece?.defect_checks_3d;
    const heightChecks = heights ? [
      ["引线高度", checkValue(heights.wire_height_3d)],
      ["平台侧焊点／焊脚高度", checkValue(heights.solder_platform_height_3d)],
      ["芯片侧焊点／焊脚高度", checkValue(heights.solder_chip_height_3d)],
    ] : [
      ["引线高度", Array.isArray(piece?.wire_measurements) && piece.wire_measurements.length ? piece.wire_measurements.every((x) => x.height_3d?.is_ok === true) : null, "3d"],
      ["焊脚高度", Array.isArray(piece?.solder_measurements) && piece.solder_measurements.length ? piece.solder_measurements.every((x) => x.height_3d?.is_ok === true) : null, "3d"],
    ];
    const silverBoundaryLabel = (two.silver_overflow_2d || piece?.silver_overflow_2d)?.registration?.method === "roi_inset"
      ? "银浆边界生成" : "银浆边界配准";
    const appearance = two.chip_anomaly_2d || (!workflow && piece?.chip_anomaly_2d);
    const checks = [
      ["片级结论", piece?.is_ok],
      ["配准", piece?.registration?.status === "disabled" ? "未启用" : piece?.registration?.is_valid, "3d"],
      ["2D 引线 ROI", checkValue(two.wire_bending_2d) ?? (piece?.wire_roi_checks?.length ? piece.wire_roi_checks.every((x) => x.is_ok === true) : null), "2d"],
      ["芯片旋转", checkValue(two.chip_rotation_2d), "2d"],
      ["芯片外观", checkValue(appearance), "2d"],
      ["银浆连通", checkValue(two.silver_continuity_2d || piece?.silver_continuity_2d), "2d"],
      ["银浆溢出", checkValue(two.silver_overflow_2d || piece?.silver_overflow_2d), "2d"],
      [silverBoundaryLabel, (two.silver_overflow_2d || piece?.silver_overflow_2d)?.registration?.status === "not_configured" ? null : (two.silver_overflow_2d || piece?.silver_overflow_2d)?.registration?.is_valid, "2d"],
      ...heightChecks,
      ["配准分数", piece?.registration?.score == null ? "—" : number(piece.registration.score, 4), "3d"],
    ];
    checks.forEach(([name, value, stage]) => {
      if (workflow && stage && !hasStage(piece, stage)) return;
      const card = document.createElement("div"); card.className = "check";
      const valueClass = typeof value === "boolean" || value == null ? statusClass(value) : "";
      const label = document.createElement("div"); label.textContent = name;
      const result = document.createElement("strong"); result.className = valueClass; result.textContent = typeof value === "boolean" || value == null ? statusText(value) : String(value);
      card.append(label, result);
      if (name === "芯片外观" && appearance?.skipped_chips?.length) {
        const note = document.createElement("p");
        note.textContent = `跳过 ${appearance.skipped_chips.length} 个几何无效的芯片掩码`;
        card.appendChild(note);
      }
      if (name === "银浆溢出" || name === silverBoundaryLabel) {
        const overflow = two.silver_overflow_2d || piece?.silver_overflow_2d;
        const status = { not_configured: "未标定", uncertain: "配准/测量不确定", overflow: "存在越界银浆", ok: "通过" };
        const note = document.createElement("p");
        note.textContent = overflow?.message || status[overflow?.status] || overflow?.status || "未返回边界诊断";
        if (overflow?.registration?.method === "roi_inset") {
          note.textContent = `ROI 内缩边界 · ${overflow?.message || status[overflow?.status] || overflow?.status || "边界无效"}`;
        }
        if (overflow?.registration?.fallback_used) {
          note.textContent = `已回退到模板原始点（未配准） · ${overflow.registration.message || "匹配失败"} · ${status[overflow?.status] || overflow?.status}`;
        }
        if (overflow?.boundary?.is_within_crop === false) {
          note.textContent += " · 完整边界超出 ROI，仍按原始完整多边形判断 ROI 内银浆";
        }
        if (overflow?.registration?.method === "sift_ransac" && overflow.registration.is_valid) {
          note.textContent += ` · 内点 ${overflow.registration.inliers}/${overflow.registration.matches} · 误差 ${number(overflow.registration.reprojection_error_px, 2)} px`;
        }
        card.appendChild(note);
      }
      root.appendChild(card);
    });
  }

  function renderMeasurements(piece) {
    const root = $("measurements"); root.replaceChildren();
    const wires = wireMeasurements(piece);
    const counts = { ok: 0, ng: 0, outside: 0, unknown: 0 };
    for (const item of wires) {
      const verdict = bendingView(item.bending_2d);
      counts[verdict.ok === true ? "ok" : verdict.ok === false ? "ng" : item.bending_2d?.status === "outside_rois" ? "outside" : "unknown"]++;
    }
    const roiChecks = piece?.wire_roi_checks || result2dOfPiece(piece).wire_bending_2d?.roi_checks || [];
    const missing = roiChecks.filter((roi) => roi.status === "wire_missing").length;
    $("wire-bending-summary").textContent = `弯曲：OK ${counts.ok} · NG ${counts.ng} · ROI 外 ${counts.outside}${counts.unknown ? ` · 未提供 ${counts.unknown}` : ""}${missing ? ` · 缺线 ROI ${missing}` : ""}（点击编号定位）`;
    const rows = wires.map((item) => ({ id: Number(item.instance_id), type: "wire", location: item.class_name || "引线", bend: item.bending_2d, height: item.height_3d, item }));
    (piece?.solder_measurements || []).forEach((item) => rows.push({ id: Number(item.source_instance_id), type: "solder", location: `${item.endpoint || "焊脚"} / ${item.location || "—"}`, bend: null, height: item.height_3d }));
    if (!rows.length) { root.innerHTML = `<tr><td colspan="8" class="muted">没有返回引线或焊脚测量结果</td></tr>`; return; }
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      const bend = bendingView(row.bend);
      const ok = row.height?.is_ok;
      tr.dataset.instanceId = String(row.id);
      tr.dataset.kind = row.type;
      tr.className = `${row.type === "wire" ? `bending-${bend.ok === true ? "ok" : bend.ok === false ? "ng" : "unknown"}` : ""}${state.highlight?.id === row.id && state.highlight.kind === row.type ? " selected" : ""}`;
      const values = [
        `#${row.id}`, row.location,
        row.type === "wire" ? bend.text : "—",
        row.type === "wire" ? bend.ratio : "—",
        row.type === "wire" ? bend.reason : "—",
        row.height?.is_valid === false ? "无效" : number(row.height?.height_diff_mm, 4),
        row.height?.reference || "—", statusText(ok),
      ];
      values.forEach((value, index) => {
        const cell = document.createElement("td");
        if (index === 0) {
          const button = document.createElement("button"); button.type = "button"; button.className = "row-button"; button.textContent = value;
          button.addEventListener("click", () => {
            if (row.type === "wire") focusWire(piece, row.item);
            else { state.highlight = { id: row.id, kind: row.type }; renderAll(); }
          });
          cell.appendChild(button);
        } else {
          cell.textContent = value;
          if (index === 2 || index === 3) cell.className = row.type === "wire" ? statusClass(bend.ok) : "";
          if (index === 7) cell.className = statusClass(ok);
        }
        tr.appendChild(cell);
      });
      root.appendChild(tr);
    });
  }

  function renderDetails(piece) {
    $("detail-json").textContent = JSON.stringify({ registration: piece?.registration,
      reference_planes: piece?.reference_planes, timings_2d: piece?.timings_2d,
      timings_joint_3d: piece?.timings, timings_board: data.response?.timings }, null, 2);
    const two = result2dOfPiece(piece);
    $("diagnostics-json").textContent = JSON.stringify({ chip_rotation_2d: two.chip_rotation_2d || null,
      chip_anomaly_2d: (workflow ? two.chip_anomaly_2d : (piece?.chip_anomaly_2d || two.chip_anomaly_2d)) || null,
      silver_continuity_2d: two.silver_continuity_2d || piece?.silver_continuity_2d || null,
      silver_overflow_2d: two.silver_overflow_2d || piece?.silver_overflow_2d || null }, null, 2);
    if (!workflow || !$("raw-json").textContent)
      $("raw-json").textContent = JSON.stringify(workflow?report.response:data.response, null, 2);
  }

  function refreshCalibration() {
    if (!data.calibration?.enabled) return;
    const image = selectedPiece()?.preview_2d;
    const size = data.calibration.template_size || (image ? [image.width, image.height] : []);
    const digest = data.calibration.template_sha256 || null;
    const payload = {
      mode: "polygon", coordinate_system: "template",
      template_path: data.calibration.template_path,
      template_size: size,
      template_sha256: digest,
      template_points: state.calibrationPoints.map((point) => point.map((value) => Math.round(value * 100) / 100)),
      ratio_threshold: 0.8, min_matches: 8, ransac_threshold: 8.0,
      min_inliers: 6, min_inlier_ratio: 0.15, max_image_side: 3200, max_features: 15000,
      fallback_to_template_points: true,
    };
    $("calibration-json").textContent = JSON.stringify(payload, null, 2);
    const validation = calibrationError(payload.template_points);
    $("calibration-export").disabled = !!validation || !digest;
    $("calibration-status").textContent = `${state.calibrationPoints.length} 个边界点 · 模板 ${size.join(" × ") || "尺寸未知"}${validation ? ` · ${validation}` : " · 可下载"}`;
  }

  function calibrationError(points) {
    if (points.length < 3) return "至少三个顶点";
    if (new Set(points.map((point) => point.join(","))).size !== points.length) return "顶点重复，请撤销重复点";
    const cross = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let area = 0;
    for (let i = 0; i < points.length; i++) {
      const a = points[i], b = points[(i + 1) % points.length];
      area += a[0] * b[1] - a[1] * b[0];
      for (let j = i + 1; j < points.length; j++) {
        if (j === i + 1 || (i === 0 && j === points.length - 1)) continue;
        const c = points[j], d = points[(j + 1) % points.length];
        const onSegment = (p, q, r) => Math.abs(cross(p, q, r)) < 1e-8 &&
          r[0] >= Math.min(p[0], q[0]) && r[0] <= Math.max(p[0], q[0]) &&
          r[1] >= Math.min(p[1], q[1]) && r[1] <= Math.max(p[1], q[1]);
        if ((cross(a, b, c) * cross(a, b, d) < 0 && cross(c, d, a) * cross(c, d, b) < 0) ||
            onSegment(a, b, c) || onSegment(a, b, d) || onSegment(c, d, a) || onSegment(c, d, b))
          return "边界自交，请撤销并按顺序标定";
      }
    }
    return Math.abs(area) < 1e-8 ? "边界面积为零" : "";
  }

  function renderAll() {
    updateOverview(); renderPieceButtons();
    const piece = selectedPiece();
    if(workflow){
      $("inspection").hidden=!piece;
      const show2d=hasStage(piece,"2d"),show3d=hasStage(piece,"3d");
      document.body.dataset.workflowStages=show2d&&show3d?"both":show2d?"2d":show3d?"3d":"none";
      $("panel-2d").hidden=!show2d;$("panel-3d").hidden=!show3d;
      $("view-grid").className=show2d&&show3d?"view-grid":"view-grid single-panel";
      const warnings=[];
      for(const stage of ["2d","3d"]){
        const result=piece?.workflow_stages?.[stage],label=$("stage-"+stage);
        label.hidden=result?.status!=="done";
        label.textContent=result?.status==="done"?statusText(result.is_ok)+
          (result.elapsed_ms==null?"":` · ${number(result.elapsed_ms,1)} ms`):"";
        label.className="stage-summary "+statusClass(result?.is_ok);
        if(result?.status==="failed")warnings.push(`${stage.toUpperCase()} 请求失败：${result.message}`);
        if(result?.status==="skipped")warnings.push(`${stage.toUpperCase()} 跳过：${skippedReasons[result.reason]||result.reason}`);
      }
      const notice=$("piece-stage-warnings");
      notice.hidden=!warnings.length;notice.textContent=warnings.join("\n");
    }
    if (!piece) {
      $("piece-title").textContent = "没有片数据";
      if(workflow){$("checks").replaceChildren();$("measurements").replaceChildren();renderDetails(null);}
      return;
    }
    $("piece-title").textContent = `片 ${piece.piece_id}`;
    $("piece-subtitle").textContent = [
      hasStage(piece,"2d") && `2D 尺寸 ${piece.image_2d_size?.join(" × ") || "—"}`,
      hasStage(piece,"3d") && `深度行 ${piece.depth_start_row ?? "—"}–${piece.depth_end_row ?? "—"} · 配准平移 ${number(piece.registration?.tx, 1)}, ${number(piece.registration?.ty, 1)}`,
    ].filter(Boolean).join(" · ");
    $("image2d-info").textContent = piece.preview_2d ? `${piece.preview_2d.width} × ${piece.preview_2d.height}` : "未加载原图";
    const range = piece.preview_3d?.gray_range;
    $("image3d-info").textContent = piece.preview_3d ? `${piece.preview_3d.width} × ${piece.preview_3d.height}${range ? ` · 灰度 ${number(range[0], 0)}–${number(range[1], 0)}` : ""}` : "未加载深度图";
    $("image2d-note").textContent = piece.overlay_2d_valid === false ? "原图尺寸与检测结果不一致，已停用叠加。" : "轮廓使用检测返回的原始像素坐标。";
    if(hasStage(piece,"2d"))renderCanvas($("canvas2d"), piece, "2d");
    if(hasStage(piece,"3d"))renderCanvas($("canvas3d"), piece, "3d");
    renderAlignment(piece);
    renderChecks(piece); renderMeasurements(piece); renderDetails(piece); refreshCalibration();
  }

  function bindCanvas(canvas) {
    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const view = state.views[canvas.id];
      const rect = canvas.getBoundingClientRect();
      const old = view.scale;
      const factor = event.deltaY < 0 ? 1.12 : 0.89;
      const next = Math.max(0.005, Math.min(old * factor, 12));
      const px = event.clientX - rect.left, py = event.clientY - rect.top;
      view.x = px - (px - view.x) * (next / old); view.y = py - (py - view.y) * (next / old); view.scale = next; view.fitted = true; renderAll();
    }, { passive: false });
    canvas.addEventListener("pointerdown", (event) => {
      canvas.setPointerCapture(event.pointerId);
      if (canvas.id === "canvas2d" && state.calibrationActive && !event.shiftKey) {
        const view = state.views.canvas2d, rect = canvas.getBoundingClientRect();
        const point = [(event.clientX - rect.left - view.x) / view.scale,
                       (event.clientY - rect.top - view.y) / view.scale];
        const image = selectedPiece()?.preview_2d;
        if (point[0] >= 0 && point[1] >= 0 && point[0] < Number(image?.width || Infinity) && point[1] < Number(image?.height || Infinity)) {
          state.calibrationPoints.push(point); renderAll();
        }
        return;
      }
      state.views[canvas.id].drag = { x: event.clientX, y: event.clientY };
    });
    canvas.addEventListener("pointermove", (event) => { const view = state.views[canvas.id]; if (!view.drag) return; view.x += event.clientX - view.drag.x; view.y += event.clientY - view.drag.y; view.drag = { x: event.clientX, y: event.clientY }; view.fitted = true; renderAll(); });
    canvas.addEventListener("pointerup", () => { state.views[canvas.id].drag = null; });
    canvas.addEventListener("pointercancel", () => { state.views[canvas.id].drag = null; });
    canvas.addEventListener("dblclick", () => { state.views[canvas.id].fitted = false; renderAll(); });
  }

  $("alignment-alpha").addEventListener("input",event=>{state.alignmentAlpha=Math.max(0,Math.min(1,Number(event.target.value)/100));renderAlignment(selectedPiece());});
  $("alignment-mode").addEventListener("change",event=>{state.alignmentMode=event.target.value;renderAlignment(selectedPiece());});
  $("alignment-mapped").addEventListener("change",event=>{state.alignmentMapped=event.target.checked;renderAlignment(selectedPiece());});
  $("alignment-projected").addEventListener("change",event=>{state.alignmentProjected=event.target.checked;renderAlignment(selectedPiece());});
  $("alignment-fit").addEventListener("click",()=>{state.views.canvasAlignment.fitted=false;renderAlignment(selectedPiece());});
  const checkboxState = { "show-masks": "showMasks", "show-bending": "showBending", "show-rois": "showRois", "show-points": "showPoints", "show-labels": "showLabels" };
  Object.entries(checkboxState).forEach(([id, key]) => $(id).addEventListener("change", (event) => { state[key] = event.target.checked; renderAll(); }));
  $("fit-views").addEventListener("click", () => { state.views.canvas2d.fitted = false; state.views.canvas3d.fitted = false; state.views.canvasAlignment.fitted = false; renderAll(); });
  if (data.calibration?.enabled) {
    $("calibration-panel").hidden = false;
    $("calibration-enable").addEventListener("change", (event) => {
      state.calibrationActive = event.target.checked;
      $("calibration-status").textContent = state.calibrationActive
        ? "点击 2D 原图添加点；按住 Shift 拖动平移，滚轮缩放。"
        : "浏览模式。";
    });
    $("calibration-undo").addEventListener("click", () => { state.calibrationPoints.pop(); renderAll(); });
    $("calibration-clear").addEventListener("click", () => { state.calibrationPoints = []; renderAll(); });
    $("calibration-export").addEventListener("click", () => {
      const error = calibrationError(state.calibrationPoints);
      if (error) {
        $("calibration-status").textContent = error; return;
      }
      refreshCalibration();
      const blob = new Blob([$("calibration-json").textContent + "\n"], { type: "application/json" });
      const link = document.createElement("a"); link.href = URL.createObjectURL(blob);
      link.download = "silver_boundary.json"; link.click(); URL.revokeObjectURL(link.href);
    });
  }
  $("show-silver-boundary")?.addEventListener("change", (event) => {
    state.showSilverBoundary = event.target.checked;
    renderAll();
  });
  $("export-json").addEventListener("click", () => { const blob = new Blob([JSON.stringify(workflow?report.response:data.response, null, 2)], { type: "application/json" }); const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = workflow?"workflow-result.json":`${data.board_id || "detection"}-response.json`; link.click(); URL.revokeObjectURL(link.href); });
  bindCanvas($("canvas2d")); bindCanvas($("canvas3d")); bindCanvas($("canvasAlignment"));
  window.addEventListener("keydown", (event) => {
    if (event.target && ["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName)) return;
    const list = pieces();
    if (!list.length) return;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      const idx = list.findIndex((item) => Number(item.piece_id) === state.selected);
      if (idx < 0) return;
      const next = idx + (event.key === "ArrowRight" ? 1 : -1);
      if (next >= 0 && next < list.length) {
        event.preventDefault();
        state.selected = Number(list[next].piece_id);
        state.highlight = null;
        resetViews();
        renderAll();
      }
    } else if (event.key === "f" || event.key === "F") {
      resetViews();
      renderAll();
    }
  });
  window.addEventListener("resize", () => { state.views.canvas2d.fitted = false; state.views.canvas3d.fitted = false; state.views.canvasAlignment.fitted = false; renderAll(); });
  renderTimeline();
  bindWorkflowBoards();
  renderAll();
})();
