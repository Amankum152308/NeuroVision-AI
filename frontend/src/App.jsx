import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, AlertTriangle, ArrowUpRight, Box, BrainCircuit, ChartNoAxesCombined,
  Check, ChevronDown, Clock3, CloudUpload, Database, Download, FileImage,
  FileText, Gauge, History, LayoutDashboard, Menu, Microscope, RefreshCw,
  ScanLine, ShieldCheck, Sparkles, UploadCloud, X
} from "lucide-react";
import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis
} from "recharts";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const navigation = [
  ["Dashboard", LayoutDashboard],
  ["MRI Scan Upload", CloudUpload],
  ["MRI Viewer", ScanLine],
  ["AI Segmentation", BrainCircuit],
  ["3D Tumour Visualization", Box],
  ["Tumour Analysis", Activity],
  ["Scan History", History],
  ["Model Performance", ChartNoAxesCombined],
  ["Reports", FileText],
  ["About Project", Microscope],
];

function App() {
  const [active, setActive] = useState("Dashboard");
  const [apiOnline, setApiOnline] = useState(false);
  const [scans, setScans] = useState([]);
  const [model, setModel] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [selectedId, setSelectedId] = useState("");
  const [uploading, setUploading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);
  const [mobileNav, setMobileNav] = useState(false);
  const [sliceAxis, setSliceAxis] = useState("axial");
  const [sliceIndex, setSliceIndex] = useState(0);
  const [sliceUrl, setSliceUrl] = useState("");
  const inputRef = useRef(null);

  const selected = scans.find((scan) => scan.id === selectedId) || scans[0] || null;
  useEffect(() => setSliceIndex(0), [selectedId, sliceAxis]);
  const refresh = useCallback(async () => {
    let reachedBackend = false;
    try {
      const healthResponse = await fetch(`${API}/api/health`);
      if (!healthResponse.ok) throw new Error("The backend health check failed.");
      reachedBackend = true;
      const [scansResponse, modelResponse, metricsResponse] = await Promise.all([
        fetch(`${API}/api/scans`),
        fetch(`${API}/api/models/status`),
        fetch(`${API}/api/metrics`),
      ]);
      if (![scansResponse, modelResponse, metricsResponse].every((response) => response.ok)) {
        throw new Error("The backend returned an error while refreshing workspace data.");
      }
      const [scanData, modelData, metricData] = await Promise.all([
        scansResponse.json(), modelResponse.json(), metricsResponse.json(),
      ]);
      setApiOnline(true);
      setScans(scanData.items || []);
      setModel(modelData);
      setMetrics(metricData);
      setSelectedId((previous) => previous || scanData.items?.[0]?.id || "");
    } catch (error) {
      setApiOnline(reachedBackend);
      setNotice({ type: "error", text: error.message || (reachedBackend ? "Workspace data could not be refreshed." : "Backend is offline. Start FastAPI and refresh.") });
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(refresh, 15000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  useEffect(() => {
    let activeUrl = "";
    async function loadSlice() {
      if (!selected || !["MRI Viewer", "3D Tumour Visualization"].includes(active)) {
        setSliceUrl("");
        return;
      }
      try {
        const query = new URLSearchParams({ axis: sliceAxis, index: String(sliceIndex) });
        const response = await fetch(`${API}/api/scans/${selected.id}/slice?${query}`);
        if (!response.ok) {
          const error = await response.json();
          throw new Error(error.detail || "Could not load this MRI slice.");
        }
        activeUrl = URL.createObjectURL(await response.blob());
        setSliceUrl(activeUrl);
      } catch (error) {
        setNotice({ type: "error", text: error.message });
        setSliceUrl("");
      }
    }
    loadSlice();
    return () => {
      if (activeUrl) URL.revokeObjectURL(activeUrl);
    };
  }, [active, selected, sliceAxis, sliceIndex]);

  const activity = useMemo(() => {
    const days = Array.from({ length: 7 }, (_, offset) => {
      const date = new Date();
      date.setHours(0, 0, 0, 0);
      date.setDate(date.getDate() - (6 - offset));
      const key = date.toDateString();
      return {
        day: date.toLocaleDateString(undefined, { weekday: "short" }),
        scans: scans.filter((scan) => new Date(scan.created_at).toDateString() === key).length,
      };
    });
    return days;
  }, [scans]);
  const totalBytes = scans.reduce((total, scan) => total + (scan.size_bytes || 0), 0);
  const completedScans = scans.filter((scan) => scan.status === "segmented").length;
  const fmtSize = (bytes) => bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(2)} GB`
    : bytes >= 1024 ** 2 ? `${(bytes / 1024 ** 2).toFixed(1)} MB`
      : `${Math.max(1, Math.round(bytes / 1024))} KB`;
  const announce = (text, type = "success") => setNotice({ text, type });

  async function upload(file) {
    if (!file) return;
    setNotice(null);
    setUploading(true);
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch(`${API}/api/upload`, { method: "POST", body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Upload failed.");
      setSelectedId(data.id);
      announce(`Uploaded ${data.filename}. No segmentation has been generated.`);
      await refresh();
      setActive("MRI Viewer");
    } catch (error) {
      announce(error.message || "Upload failed. Check your connection and file format.", "error");
    } finally {
      setUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  async function analyze() {
    if (!selected) return;
    setBusy(true);
    try {
      const response = await fetch(`${API}/api/analyze/${selected.id}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Analysis request failed.");
      announce(data.message, data.status === "segmented" ? "success" : "info");
      await refresh();
    } catch (error) {
      announce(error.message || "Analysis could not reach the backend.", "error");
    } finally {
      setBusy(false);
    }
  }

  async function downloadReport() {
    if (!selected) return;
    setBusy(true);
    try {
      const response = await fetch(`${API}/api/reports/${selected.id}`);
      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.detail || "Report generation failed.");
      }
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = `neurovision-report-${selected.id.slice(0, 8)}.pdf`;
      link.click();
      URL.revokeObjectURL(url);
      announce("Research report downloaded.");
    } catch (error) {
      announce(error.message || "Report generation failed.", "error");
    } finally {
      setBusy(false);
    }
  }

  function navigate(label) {
    setActive(label);
    setMobileNav(false);
    setNotice(null);
  }

  const headingText = {
    Dashboard: "Your research workspace",
    "MRI Scan Upload": "Upload MRI data",
    "MRI Viewer": "MRI Viewer",
    "AI Segmentation": "AI Segmentation",
    "3D Tumour Visualization": "3D Tumour Visualization",
    "Tumour Analysis": "Tumour Analysis",
    "Scan History": "Scan History",
    "Model Performance": "Model Performance",
    Reports: "Research Reports",
    "About Project": "About NeuroVision AI",
  }[active];

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNav ? "show" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><BrainCircuit size={23} /></div>
          <div><b>neurovision<span>.</span></b><small>AI IMAGING WORKSPACE</small></div>
          <button className="icon-btn mobile-close" onClick={() => setMobileNav(false)} aria-label="Close navigation"><X size={18} /></button>
        </div>
        <div className="workspace-switch">
          <div className="workspace-avatar">NV</div>
          <div className="workspace-label"><b>Research workspace</b><small>Local environment</small></div>
          <ChevronDown size={15} />
        </div>
        <div className="nav-caption">WORKSPACE</div>
        <nav className="primary-navigation">
          {navigation.map(([label, Icon]) => (
            <button key={label} className={`nav-link ${active === label ? "active" : ""}`} onClick={() => navigate(label)}>
              <Icon size={17} /><span>{label}</span>
              {label === "Scan History" && scans.length > 0 && <em>{scans.length}</em>}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="storage-card">
            <div className="storage-top"><Database size={15} /><span>Local scan storage</span></div>
            <div className="storage-bar"><i style={{ width: `${Math.min(scans.length * 8, 92)}%` }} /></div>
            <small>{scans.length} scans · {fmtSize(totalBytes)}</small>
          </div>
          <div className="profile-row"><div className="profile-avatar">NV</div><div><b>Researcher</b><small>Local session</small></div></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="top-left">
            <button className="icon-btn mobile-menu" onClick={() => setMobileNav(true)} aria-label="Open navigation"><Menu size={19} /></button>
            <div className="breadcrumb">Workspace <span>/</span> <b>{active}</b></div>
          </div>
          <div className="top-actions">
            <div className={`connection ${apiOnline ? "online" : "offline"}`}><i />{apiOnline ? "API connected" : "API offline"}</div>
            <button className="icon-btn" title="Refresh workspace" onClick={refresh}><RefreshCw size={17} /></button>
            <div className="top-avatar">NV</div>
          </div>
        </header>

        <div className="content">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span className="eyebrow-dot" /> MEDICAL IMAGING RESEARCH</div>
              <h1>{headingText}</h1>
              <p>{active === "Dashboard" ? "A truthful view of your local MRI research workflow." : "Review locally stored imaging and research workflow status."}</p>
            </div>
            <button className="primary-btn" onClick={() => navigate("MRI Scan Upload")}><UploadCloud size={17} /> Upload MRI scan</button>
            <input ref={inputRef} type="file" hidden accept=".dcm,.nii,.gz,.zip" onChange={(event) => upload(event.target.files?.[0])} />
          </section>

          {notice && <div className={`notice ${notice.type}`}><span>{notice.type === "success" ? <Check size={16} /> : <AlertTriangle size={16} />}</span>{notice.text}<button onClick={() => setNotice(null)} aria-label="Dismiss message"><X size={15} /></button></div>}

          {active === "Dashboard" && <Dashboard
            scans={scans} activity={activity} metrics={metrics} model={model}
            totalBytes={totalBytes} completedScans={completedScans} fmtSize={fmtSize}
            onNavigate={navigate} onSelect={(scan) => { setSelectedId(scan.id); navigate("MRI Viewer"); }}
            onUpload={() => inputRef.current?.click()}
          />}
          {active === "MRI Scan Upload" && <UploadPage uploading={uploading} onChoose={() => inputRef.current?.click()} />}
          {active === "MRI Viewer" && <ViewerPage scan={selected} scans={scans} imageUrl={sliceUrl} axis={sliceAxis} index={sliceIndex}
            onSelect={setSelectedId} onAxis={setSliceAxis} onIndex={setSliceIndex} />}
          {active === "AI Segmentation" && <SegmentationPage scan={selected} busy={busy} onAnalyze={analyze} />}
          {active === "3D Tumour Visualization" && <VisualizationPage scan={selected} imageUrl={sliceUrl} axis={sliceAxis} index={sliceIndex}
            onAxis={setSliceAxis} onIndex={setSliceIndex} />}
          {active === "Tumour Analysis" && <AnalysisPage scan={selected} />}
          {active === "Scan History" && <HistoryPage scans={scans} onSelect={(scan) => { setSelectedId(scan.id); navigate("MRI Viewer"); }} />}
          {active === "Model Performance" && <PerformancePage model={model} metrics={metrics} />}
          {active === "Reports" && <ReportsPage scan={selected} scans={scans} busy={busy} onSelect={setSelectedId} onDownload={downloadReport} />}
          {active === "About Project" && <AboutPage />}

          <section className="disclaimer"><AlertTriangle size={15} /><span><b>Research prototype only.</b> This software is not a clinical diagnostic system and must not be used for diagnosis or treatment.</span></section>
          <footer>NEUROVISION AI <span>EDUCATIONAL MRI RESEARCH WORKSPACE</span><span>v0.2.0</span></footer>
        </div>
      </main>
    </div>
  );
}

function Dashboard({ scans, activity, metrics, model, totalBytes, completedScans, fmtSize, onNavigate, onSelect, onUpload }) {
  return (
    <>
      <section className="hero-card">
        <div className="hero-glow" />
        <div className="hero-copy">
          <div className="hero-tag"><Sparkles size={13} /> VESTIBULAR SCHWANNOMA MRI RESEARCH</div>
          <h2>See beyond the<br /><span>scan.</span></h2>
          <p>Review MRI metadata, prepare a reproducible dataset and evaluate genuine model outputs.</p>
          <button className="hero-btn" onClick={onUpload}>Start with an MRI <ArrowUpRight size={16} /></button>
        </div>
        <div className="hero-art">
          <div className="orbit orbit-one" /><div className="orbit orbit-two" />
          <div className="brain-core"><BrainCircuit size={100} strokeWidth={1} /></div>
          <div className="scan-chip chip-a"><Activity size={14} /> MRI ANALYSIS</div>
          <div className="scan-chip chip-b"><Box size={14} /> 3D WORKFLOW</div>
          <div className="scan-chip chip-c"><Microscope size={14} /> AI RESEARCH</div>
        </div>
        <div className="hero-foot"><span><ShieldCheck size={14} /> Research & educational use</span><span>NEUROVISION AI <b>01 / 10</b></span></div>
      </section>

      <section className="stat-grid">
        <Stat icon={ScanLine} label="Uploaded scans" value={scans.length} note="Persisted in local scan history" tone="cyan" />
        <Stat icon={Check} label="Successfully segmented" value={completedScans} note="Completed model inferences only" tone="green" />
        <Stat icon={Database} label="Data received" value={fmtSize(totalBytes)} note="Local upload total" tone="violet" />
        <Stat icon={Gauge} label="Test Dice" value={metrics?.available ? Number(metrics.metrics?.dice).toFixed(3) : "—"}
          note={metrics?.available ? `${metrics.evaluated_subjects} held-out test patients` : "Shown only after real test evaluation"} tone="amber" />
      </section>

      <section className="two-col">
        <div className="panel chart-panel">
          <div className="panel-head"><div><h3>Workspace activity</h3><p>Uploaded scans recorded by this backend · last 7 days</p></div><Clock3 size={17} className="muted-icon" /></div>
          {scans.length ? <div className="chart-wrap">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={activity} margin={{ top: 10, right: 5, left: -20, bottom: 0 }}>
                <defs><linearGradient id="scanFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#42d6d0" stopOpacity={0.24} /><stop offset="100%" stopColor="#42d6d0" stopOpacity={0} /></linearGradient></defs>
                <CartesianGrid stroke="#1d2b3b" vertical={false} />
                <XAxis dataKey="day" axisLine={false} tickLine={false} tick={{ fill: "#75869b", fontSize: 11 }} dy={10} />
                <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: "#75869b", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#101e2d", border: "1px solid #29394c", borderRadius: 10, color: "#eaf2fb" }} />
                <Area type="monotone" dataKey="scans" stroke="#42d6d0" strokeWidth={2.5} fill="url(#scanFill)" />
              </AreaChart>
            </ResponsiveContainer>
          </div> : <div className="panel-empty">Upload data to see actual workspace activity. No sample values are shown.</div>}
        </div>
        <div className="panel quick-panel">
          <div className="panel-head"><div><h3>Research workflow</h3><p>Continue from your current milestone</p></div><Sparkles size={17} className="muted-icon" /></div>
          <Quick icon={CloudUpload} title="Upload MRI data" desc="DICOM, NIfTI or ZIP archive" onClick={() => onNavigate("MRI Scan Upload")} />
          <Quick icon={ScanLine} title="Review an MRI" desc="Open a local image slice" onClick={() => onNavigate("MRI Viewer")} />
          <Quick icon={BrainCircuit} title="Model pipeline" desc={model?.message || "Check model readiness"} onClick={() => onNavigate("AI Segmentation")} />
          <Quick icon={Box} title="3D visualization" desc="Requires a real segmentation mask" onClick={() => onNavigate("3D Tumour Visualization")} />
        </div>
      </section>

      <section className="panel table-panel">
        <div className="panel-head"><div><h3>Recent scans</h3><p>Local uploads · filenames are replaced with anonymous scan references</p></div><button className="text-btn" onClick={() => onNavigate("Scan History")}>View history <ArrowUpRight size={14} /></button></div>
        {scans.length ? <div className="table-scroll"><table><thead><tr><th>SCAN</th><th>FORMAT</th><th>SIZE</th><th>STATUS</th><th /></tr></thead><tbody>
          {scans.slice(0, 5).map((scan) => <ScanRow key={scan.id} scan={scan} onClick={() => onSelect(scan)} fmtSize={fmtSize} />)}
        </tbody></table></div> : <EmptyState title="No scans uploaded yet" text="Upload a DICOM or NIfTI file to begin inspecting local image metadata." onClick={onUpload} />}
      </section>
    </>
  );
}

function UploadPage({ uploading, onChoose }) {
  return <section className="panel workflow-panel">
    <div className="panel-head"><div><h3>Choose MRI data</h3><p>Accepted: DICOM (.dcm), NIfTI (.nii/.nii.gz), or ZIP for archive inventory. ZIP contents are not extracted automatically.</p></div><CloudUpload size={19} className="muted-icon" /></div>
    <div className="upload-drop"><div className="empty-icon"><FileImage size={24} /></div><b>{uploading ? "Uploading and validating…" : "Select a scan file"}</b><p>Files remain on this computer. Maximum upload size: 512 MB.</p><button className="outline-btn" disabled={uploading} onClick={onChoose}><UploadCloud size={15} />{uploading ? "Please wait" : "Choose file"}</button></div>
    <p className="support-note"><ShieldCheck size={15} /> Patient-identifying DICOM metadata is not included in API responses. Original files should not be committed or shared.</p>
  </section>;
}

function ViewerPage({ scan, scans, imageUrl, axis, index, onSelect, onAxis, onIndex }) {
  if (!scan) return <EmptyState title="No MRI scan selected" text="Upload a DICOM or NIfTI scan to open the viewer." />;
  const dimensions = scan.metadata?.canonical_dimensions || scan.metadata?.dimensions;
  const maxIndex = Math.max(0, (dimensions?.[axis === "axial" ? 2 : axis === "coronal" ? 1 : 0] || 1) - 1);
  return <section className="two-col viewer-layout">
    <div className="panel">
      <div className="panel-head"><div><h3>MRI slice viewer</h3><p>{scan.filename} · {scan.metadata?.format}</p></div><select className="select-pill" value={scan.id} onChange={(event) => onSelect(event.target.value)}>{scans.map((item) => <option key={item.id} value={item.id}>{item.filename}</option>)}</select></div>
      <div className="mri-image-frame">{imageUrl ? <img src={imageUrl} alt={scan.metadata?.format === "DICOM" ? "DICOM acquisition-plane image" : `${axis} MRI slice`} /> : <div className="panel-empty">Loading image slice…</div>}</div>
      <SliceControls axis={axis} index={index} maxIndex={maxIndex + 1} onAxis={onAxis} onIndex={onIndex} disablePlane={scan.metadata?.format === "DICOM"} />
      <p className="support-note">NIfTI planes are displayed in canonical orientation. A single DICOM is shown in its acquisition plane, which may be oblique. A red overlay appears only for an actual completed model inference.</p>
    </div>
    <div className="panel metadata-panel"><h3>Safe scan metadata</h3><InfoRow label="Scan reference" value={scan.id.slice(0, 8)} /><InfoRow label="Format" value={scan.metadata?.format || "Unavailable"} /><InfoRow label="Dimensions" value={scan.metadata?.dimensions?.join(" × ") || "Not available"} /><InfoRow label="Voxel spacing" value={scan.metadata?.voxel_spacing_mm?.map((value) => `${value} mm`).join(" · ") || "Not available"} /><InfoRow label="Geometry" value={scan.metadata?.geometry_status || "Not validated"} /><InfoRow label="Processing" value={scan.status} /></div>
  </section>;
}

function SegmentationPage({ scan, busy, onAnalyze }) {
  return <section className="panel workflow-panel">
    <div className="panel-head"><div><h3>Inference status</h3><p>Only completed checkpoint inference is marked as segmented.</p></div><BrainCircuit size={19} className="muted-icon" /></div>
    <div className="model-state"><div className="state-indicator">{scan?.status === "segmented" ? <Check /> : <AlertTriangle />}</div><div><b>{scan?.status === "segmented" ? "Inference completed" : "Model not trained yet"}</b><p>{scan?.status === "segmented" ? "A prediction was generated by the configured model checkpoint." : "Model not trained yet — please prepare dataset and train the model."}</p></div></div>
    {scan ? <div className="panel-actions"><span>Selected scan: <b>{scan.filename}</b></span><button className="primary-btn" disabled={busy} onClick={onAnalyze}><BrainCircuit size={16} />{busy ? "Running inference…" : "Run inference"}</button></div> : <EmptyState title="No scan selected" text="Upload a scan before requesting inference." />}
    <p className="support-note">A scan is never marked segmented until model inference returns successfully and a mask file is saved. A checkpoint alone is not evidence that inference ran.</p>
  </section>;
}

function VisualizationPage({ scan, imageUrl, axis, index, onAxis, onIndex }) {
  const hasMask = scan?.status === "segmented";
  const dimensions = scan?.metadata?.canonical_dimensions || scan?.metadata?.dimensions || [];
  return <section className="panel workflow-panel">
    <div className="panel-head"><div><h3>3D surface reconstruction</h3><p>Geometry is shown only when generated from a real segmentation mask.</p></div><Box size={19} className="muted-icon" /></div>
    {hasMask ? <>
      <div className="model-state"><div className="state-indicator"><Check /></div><div><b>Real segmentation mask available</b><p>The Three.js surface below is reconstructed from the saved model inference mask, not a sample shape.</p></div></div>
      <SurfaceViewer scanId={scan.id} />
      <div className="mri-image-frame small">{imageUrl ? <img src={imageUrl} alt={`${axis} MRI slice with real segmentation overlay`} /> : <div className="panel-empty">Loading MRI and mask overlay…</div>}</div>
      <SliceControls axis={axis} index={index} maxIndex={dimensions[axis === "axial" ? 2 : axis === "coronal" ? 1 : 0] || 1} onAxis={onAxis} onIndex={onIndex} />
    </> : <div className="placeholder-card"><div className="empty-icon"><Box size={24} /></div><b>No valid segmentation mask available</b><p>A trained model checkpoint and successful inference are required before tumour geometry or volume can be displayed.</p></div>}
  </section>;
}

function SurfaceViewer({ scanId }) {
  const mountRef = useRef(null);
  const [status, setStatus] = useState("loading");
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    let renderer;
    let controls;
    let geometry;
    let material;
    let observer;
    let animationFrame;

    async function renderSurface() {
      try {
        const response = await fetch(`${API}/api/scans/${scanId}/surface`, { signal: controller.signal });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Surface reconstruction failed.");
        if (controller.signal.aborted || !mountRef.current) return;

        const width = Math.max(1, mountRef.current.clientWidth);
        const height = Math.max(1, mountRef.current.clientHeight);
        const scene = new THREE.Scene();
        scene.background = new THREE.Color("#06111b");
        const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100000);
        geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", new THREE.Float32BufferAttribute(data.vertices_mm.flat(), 3));
        geometry.setIndex(data.faces.flat());
        geometry.computeVertexNormals();
        geometry.computeBoundingBox();
        const center = new THREE.Vector3();
        geometry.boundingBox.getCenter(center);
        geometry.translate(-center.x, -center.y, -center.z);
        geometry.computeBoundingSphere();

        material = new THREE.MeshStandardMaterial({ color: "#59dcd2", roughness: 0.52, metalness: 0.08 });
        scene.add(new THREE.Mesh(geometry, material));
        scene.add(new THREE.AmbientLight("#b5d6e8", 1.7));
        const keyLight = new THREE.DirectionalLight("#ffffff", 2.4);
        keyLight.position.set(1, 2, 3);
        scene.add(keyLight);

        const radius = Math.max(1, geometry.boundingSphere.radius);
        camera.position.set(radius * 1.8, radius * 1.4, radius * 2.8);
        renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.setSize(width, height);
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        mountRef.current.replaceChildren(renderer.domElement);
        controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.minDistance = radius * 1.1;
        controls.maxDistance = radius * 8;

        const resize = () => {
          if (!mountRef.current || !renderer) return;
          const nextWidth = Math.max(1, mountRef.current.clientWidth);
          const nextHeight = Math.max(1, mountRef.current.clientHeight);
          camera.aspect = nextWidth / nextHeight;
          camera.updateProjectionMatrix();
          renderer.setSize(nextWidth, nextHeight);
        };
        observer = new ResizeObserver(resize);
        observer.observe(mountRef.current);
        const animate = () => {
          animationFrame = requestAnimationFrame(animate);
          controls.update();
          renderer.render(scene, camera);
        };
        animate();
        setStatus("ready");
      } catch (caught) {
        if (caught.name !== "AbortError") {
          setError(caught.message || "3D surface could not be rendered.");
          setStatus("error");
        }
      }
    }

    renderSurface();
    return () => {
      controller.abort();
      cancelAnimationFrame(animationFrame);
      observer?.disconnect();
      controls?.dispose();
      geometry?.dispose();
      material?.dispose();
      renderer?.dispose();
      mountRef.current?.replaceChildren();
    };
  }, [scanId]);

  return <div className="surface-frame">
    <div className="surface-canvas" ref={mountRef} />
    {status === "loading" && <div className="surface-overlay">Building a surface from the saved model mask…</div>}
    {status === "error" && <div className="surface-overlay error">{error}</div>}
    {status === "ready" && <div className="surface-caption">Model-generated mask · rotate to inspect</div>}
  </div>;
}

function AnalysisPage({ scan }) {
  const inference = scan?.status === "segmented";
  return <section className="panel workflow-panel">
    <div className="panel-head"><div><h3>Tumour analysis</h3><p>Measurements are derived from a valid, saved segmentation mask only.</p></div><Activity size={18} className="muted-icon" /></div>
    {!scan ? <EmptyState title="No scan selected" text="Select a scan from history to inspect analysis status." /> : inference
      ? <div className="stat-grid analysis-stats"><Stat icon={Activity} label="Tumour volume" value={scan.tumour_volume_ml != null ? `${scan.tumour_volume_ml.toFixed(3)} mL` : "Unavailable"} note="Calculated from mask voxels and image spacing" tone="cyan" /><Stat icon={Gauge} label="Model version" value={scan.model_version || "Recorded"} note="Checkpoint identifier" tone="violet" /></div>
      : <div className="placeholder-card"><div className="empty-icon"><Activity size={24} /></div><b>No valid tumour measurement</b><p>Volume, tumour geometry and evaluation measures are not available until a real segmentation mask has been generated.</p></div>}
  </section>;
}

function HistoryPage({ scans, onSelect }) {
  return <section className="panel table-panel history-panel"><div className="panel-head"><div><h3>Scan history</h3><p>Persistent scan records stored by the local FastAPI backend.</p></div><History size={17} className="muted-icon" /></div>
    {scans.length ? <div className="table-scroll"><table><thead><tr><th>SCAN</th><th>FORMAT</th><th>SIZE</th><th>STATUS</th><th /></tr></thead><tbody>{scans.map((scan) => <ScanRow key={scan.id} scan={scan} onClick={() => onSelect(scan)} />)}</tbody></table></div> : <EmptyState title="No scan history" text="Uploaded scans will appear here." />}
  </section>;
}

function PerformancePage({ model, metrics }) {
  return <section className="panel workflow-panel">
    <div className="panel-head"><div><h3>Model readiness & evaluation</h3><p>Evaluation metrics appear only after a real held-out test run.</p></div><Gauge size={18} className="muted-icon" /></div>
    <div className="model-state"><div className="state-indicator">{model?.model_ready ? <Check /> : <AlertTriangle />}</div><div><b>{model?.model_ready ? "Checkpoint detected" : "Model not trained yet"}</b><p>{model?.message || "Model not trained yet — please prepare dataset and train the model."}</p></div></div>
    {metrics?.available ? <div className="stat-grid analysis-stats">
      <Stat icon={Gauge} label="Test Dice" value={metrics.metrics?.dice?.toFixed(4) ?? "—"} note={`${metrics.evaluated_subjects} held-out test subjects`} tone="cyan" />
      <Stat icon={ChartNoAxesCombined} label="Test IoU" value={metrics.metrics?.iou?.toFixed(4) ?? "—"} note="Held-out test subjects" tone="violet" />
      <Stat icon={Activity} label="HD95" value={metrics.metrics?.hd95_mm == null ? "N/A" : `${metrics.metrics.hd95_mm.toFixed(2)} mm`} note="Not defined when surfaces are empty" tone="amber" />
    </div> : <div className="placeholder-card compact"><b>No evaluation results available</b><p>Dice, IoU and HD95 are intentionally omitted until evaluation runs against held-out patients.</p></div>}
  </section>;
}

function ReportsPage({ scan, scans, busy, onSelect, onDownload }) {
  return <section className="panel workflow-panel">
    <div className="panel-head"><div><h3>Download research report</h3><p>PDF includes only safe metadata and measurements that actually exist.</p></div><FileText size={18} className="muted-icon" /></div>
    {scans.length ? <div className="report-actions"><select className="select-pill" value={scan?.id || ""} onChange={(event) => onSelect(event.target.value)}>{scans.map((item) => <option key={item.id} value={item.id}>{item.filename} · {item.id.slice(0, 8)}</option>)}</select><button className="primary-btn" disabled={!scan || busy} onClick={onDownload}><Download size={16} />{busy ? "Preparing…" : "Download PDF report"}</button></div> : <EmptyState title="No reportable scans" text="Upload a scan to create a research report." />}
    <p className="support-note">Reports include a research-only disclaimer. No tumour volume or evaluation metrics are printed unless computed from a valid mask or test evaluation.</p>
  </section>;
}

function AboutPage() {
  return <section className="panel workflow-panel about-panel">
    <div className="panel-head"><div><h3>Research platform scope</h3><p>Vestibular Schwannoma MRI segmentation and 3D analysis education.</p></div><Microscope size={19} className="muted-icon" /></div>
    <InfoRow label="Dataset" value="TCIA Vestibular-Schwannoma-SEG-Feb-2021" /><InfoRow label="Manifest status" value="Manifest present; not the imaging dataset" />
    <InfoRow label="Model status" value="Not trained until a dataset is prepared and training completes" /><InfoRow label="Privacy" value="Patient-identifying DICOM tags are excluded from API metadata responses" />
    <div className="support-note">Download the manifest collection with the official NBIA Data Retriever, place downloaded files in data/raw, and run <code>py -3.11 backend/scripts/prepare_dataset.py --input data/raw</code>. Review image-mask geometry and patient splits before training.</div>
  </section>;
}

function SliceControls({ axis, index, maxIndex, onAxis, onIndex, disablePlane = false }) {
  return <div className="slice-controls">{disablePlane
    ? <label>Plane <span>Acquisition plane</span></label>
    : <label>Plane <select value={axis} onChange={(event) => { onAxis(event.target.value); onIndex(0); }}><option value="axial">Axial</option><option value="coronal">Coronal</option><option value="sagittal">Sagittal</option></select></label>}
    <label>Slice <input type="range" min="0" max={Math.max(0, maxIndex - 1)} value={Math.min(index, maxIndex - 1)} onChange={(event) => onIndex(Number(event.target.value))} /><span>{Math.min(index, maxIndex - 1)} / {Math.max(0, maxIndex - 1)}</span></label></div>;
}

function Stat({ icon: Icon, label, value, note, tone }) {
  return <div className="stat-card"><div className={`stat-icon ${tone}`}><Icon size={18} /></div><div className="stat-label">{label}</div><div className="stat-value">{value}</div><div className="stat-note">{note}</div></div>;
}
function Quick({ icon: Icon, title, desc, onClick }) {
  return <button className="quick-action" onClick={onClick}><div className="quick-icon"><Icon size={17} /></div><div><b>{title}</b><small>{desc}</small></div><ArrowUpRight size={15} className="quick-arrow" /></button>;
}
function EmptyState({ title, text, onClick }) {
  return <div className="empty-state"><div className="empty-icon"><FileImage size={24} /></div><b>{title}</b><p>{text}</p>{onClick && <button className="outline-btn" onClick={onClick}><UploadCloud size={15} /> Choose MRI file</button>}</div>;
}
function ScanRow({ scan, onClick, fmtSize = (bytes) => `${Math.round(bytes / 1024)} KB` }) {
  return <tr onClick={() => onClick(scan)}><td><div className="file-cell"><div className="file-icon"><FileImage size={16} /></div><div><b>{scan.filename}</b><small>Scan reference · {scan.id.slice(0, 8)}</small></div></div></td><td>{scan.metadata?.format || "File"}</td><td>{fmtSize(scan.size_bytes || 0)}</td><td><span className={`status-pill ${scan.status === "segmented" ? "" : "pending"}`}><i />{scan.status === "segmented" ? "Segmented" : "Uploaded"}</span></td><td><button className="icon-btn" aria-label="Open scan"><ArrowUpRight size={15} /></button></td></tr>;
}
function InfoRow({ label, value }) {
  return <div className="info-row"><span>{label}</span><b>{value}</b></div>;
}

export default App;
