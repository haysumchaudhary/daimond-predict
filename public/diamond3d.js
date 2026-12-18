/* Interactive 3D Brilliant-Cut Diamond Canvas Renderer */
(() => {
  const COLOR_TINT = {
    D: [235, 248, 255],
    E: [232, 246, 255],
    F: [228, 243, 252],
    G: [238, 244, 244],
    H: [246, 244, 232],
    I: [250, 241, 214],
    J: [252, 238, 196],
  };

  class Diamond3D {
    constructor(canvasId) {
      this.canvas = document.getElementById(canvasId);
      if (!this.canvas) return;
      this.ctx = this.canvas.getContext("2d");
      this.rotY = 0.4;
      this.rotX = 0.36;
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;
      this.spec = { carat: 1.0, depth: 61.8, table: 56.0, lw: 1.0, color: "G", cut: "Ideal" };
      this._bindEvents();
      this._animate();
    }

    setSpec(spec) {
      this.spec = { ...this.spec, ...spec };
    }

    _bindEvents() {
      const start = (x, y) => {
        this.dragging = true;
        this.lastX = x;
        this.lastY = y;
      };
      const move = (x, y) => {
        if (!this.dragging) return;
        this.rotY += (x - this.lastX) * 0.012;
        this.rotX = Math.max(-1.15, Math.min(1.15, this.rotX + (y - this.lastY) * 0.012));
        this.lastX = x;
        this.lastY = y;
      };
      const stop = () => { this.dragging = false; };

      this.canvas.addEventListener("mousedown", (e) => start(e.clientX, e.clientY));
      window.addEventListener("mousemove", (e) => move(e.clientX, e.clientY));
      window.addEventListener("mouseup", stop);
      this.canvas.addEventListener("touchstart", (e) => {
        if (e.touches[0]) start(e.touches[0].clientX, e.touches[0].clientY);
      }, { passive: true });
      this.canvas.addEventListener("touchmove", (e) => {
        if (e.touches[0]) move(e.touches[0].clientX, e.touches[0].clientY);
      }, { passive: true });
      window.addEventListener("touchend", stop);
    }

    _buildMesh() {
      const n = 16;
      const tableR = Math.max(0.42, Math.min(0.75, this.spec.table / 100));
      const totalDepth = Math.max(0.85, Math.min(1.55, (this.spec.depth / 61.5) * 1.24));
      const crownH = totalDepth * 0.27;
      const girdleHalf = 0.045;
      const pavH = totalDepth * 0.69;
      const lw = Math.max(0.75, Math.min(1.35, this.spec.lw || 1.0));

      const verts = [];
      const addV = (x, y, z) => {
        verts.push([x * lw, y, z]);
        return verts.length - 1;
      };

      const tableIdx = [];
      const girdleTopIdx = [];
      const girdleBotIdx = [];

      for (let i = 0; i < n; i++) {
        const a = (i / n) * Math.PI * 2;
        const rMod = i % 2 === 0 ? 1.0 : 0.96;
        tableIdx.push(addV(Math.cos(a) * tableR * rMod, -crownH, Math.sin(a) * tableR * rMod));
        girdleTopIdx.push(addV(Math.cos(a) * 1.0, -girdleHalf, Math.sin(a) * 1.0));
        girdleBotIdx.push(addV(Math.cos(a) * 1.0, girdleHalf, Math.sin(a) * 1.0));
      }
      const culetIdx = addV(0, pavH, 0);

      const faces = [];
      // Table polygon
      faces.push({ idx: tableIdx, kind: "table" });
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        faces.push({ idx: [tableIdx[i], tableIdx[j], girdleTopIdx[j], girdleTopIdx[i]], kind: "crown" });
        faces.push({ idx: [girdleTopIdx[i], girdleTopIdx[j], girdleBotIdx[j], girdleBotIdx[i]], kind: "girdle" });
        faces.push({ idx: [girdleBotIdx[i], girdleBotIdx[j], culetIdx], kind: "pavilion" });
      }
      return { verts, faces };
    }

    _project(v, w, h, scale) {
      const cy = Math.cos(this.rotY), sy = Math.sin(this.rotY);
      const cx = Math.cos(this.rotX), sx = Math.sin(this.rotX);

      let x = v[0] * cy - v[2] * sy;
      let z = v[0] * sy + v[2] * cy;
      let y = v[1] * cx - z * sx;
      let z2 = v[1] * sx + z * cx;

      const dist = 4.2;
      const p = dist / (dist + z2);
      return [w / 2 + x * scale * p, h / 2 + y * scale * p, z2, [x, y, z2]];
    }

    _render() {
      const dpr = window.devicePixelRatio || 1;
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width === 0) return;
      const w = Math.round(rect.width * dpr);
      const h = Math.round(rect.height * dpr);
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }

      const ctx = this.ctx;
      ctx.clearRect(0, 0, w, h);

      const scale = Math.min(w, h) * (0.31 + Math.min(this.spec.carat, 3.5) * 0.025);
      const { verts, faces } = this._buildMesh();
      const proj = verts.map((v) => this._project(v, w, h, scale));

      const tint = COLOR_TINT[this.spec.color] || [235, 246, 255];
      const lightDir = [0.42, -0.78, -0.45];
      const cutBoost = { Ideal: 1.0, Premium: 0.94, "Very Good": 0.87, Good: 0.78, Fair: 0.68 }[this.spec.cut] || 0.9;

      // Sort faces painter's algorithm by average z
      const sorted = faces
        .map((f) => {
          const pts = f.idx.map((id) => proj[id]);
          const avgZ = pts.reduce((s, p) => s + p[2], 0) / pts.length;
          const a = pts[0][3], b = pts[1][3], c = pts[2][3];
          const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
          const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
          const nx = uy * vz - uz * vy;
          const ny = uz * vx - ux * vz;
          const nz = ux * vy - uy * vx;
          const nLen = Math.hypot(nx, ny, nz) || 1;
          const dot = Math.abs((nx * lightDir[0] + ny * lightDir[1] + nz * lightDir[2]) / nLen);
          return { f, pts, avgZ, dot };
        })
        .sort((a, b) => b.avgZ - a.avgZ);

      sorted.forEach(({ f, pts, dot }, idx) => {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.closePath();

        const sparkle = (0.35 + dot * 0.75) * cutBoost;
        let r = Math.min(255, Math.round(tint[0] * sparkle));
        let g = Math.min(255, Math.round(tint[1] * sparkle));
        let b = Math.min(255, Math.round(tint[2] * sparkle));
        // Subtle dispersion fire tint on bright crown/pavilion facets
        if (dot > 0.78 && f.kind !== "girdle") {
          if (idx % 3 === 0) { r = Math.min(255, r + 35); b = Math.min(255, b + 45); }
          else if (idx % 3 === 1) { g = Math.min(255, g + 35); b = Math.min(255, b + 40); }
        }
        const alpha = f.kind === "table" ? 0.36 : f.kind === "crown" ? 0.44 : 0.30;
        ctx.fillStyle = `rgba(${r},${g},${b},${alpha})`;
        ctx.fill();
        ctx.strokeStyle = `rgba(186,230,253,${0.42 + dot * 0.4})`;
        ctx.lineWidth = Math.max(1, dpr * 0.9);
        ctx.stroke();
      });
    }

    _animate() {
      if (!this.dragging) this.rotY += 0.008;
      this._render();
      requestAnimationFrame(() => this._animate());
    }
  }

  window.Diamond3D = Diamond3D;
})();
