
import Papa from "papaparse";
import { useEffect, useState } from "react";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BarChart3,
  Bell,
  CheckCircle2,
  ChevronDown,
  CircleHelp,
  Database,
  FileSearch,
  FileUp,
  Gauge,
  LayoutDashboard,
  Menu,
  Network,
  RefreshCw,
  Search,
  Settings,
  Shield,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Wifi,
  X,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./App.css";

const navigation = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Traffic Analysis", icon: Network },
  { label: "Model Comparison", icon: BarChart3 },
  { label: "Feature Selection", icon: SlidersHorizontal },
];

const methods = [
  "ANOVA",
  "Chi-Square",
  "Mutual Information",
  "Pearson Correlation",
  "Logistic L1",
  "Random Forest",
  "RFE",
  "LASSO",
];

function Sidebar({ activePage, onNavigate, open, onClose }) {
  return (
    <>
      {open && <button className="mobile-overlay" onClick={onClose} aria-label="Close menu" />}
      <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Shield size={23} /></div>
          <div>
            <div className="brand-name">NetSentinel</div>
            <div className="brand-caption">INTRUSION INTELLIGENCE</div>
          </div>
          <button className="icon-button mobile-close" onClick={onClose} aria-label="Close menu">
            <X size={19} />
          </button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="navigation">
          {navigation.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${activePage === label ? "nav-active" : ""}`}
              onClick={() => {
                onNavigate(label);
                onClose();
              }}
            >
              <Icon size={19} strokeWidth={1.8} />
              <span>{label}</span>
              {label === "Traffic Analysis" && <span className="nav-dot" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-divider" />
        <div className="workspace-label">SYSTEM</div>
        <button className="nav-item" onClick={() => onNavigate("System Status")}>
          <Gauge size={19} strokeWidth={1.8} />
          <span>System Status</span>
        </button>
        <button className="nav-item" onClick={() => onNavigate("Settings")}>
          <Settings size={19} strokeWidth={1.8} />
          <span>Settings</span>
        </button>

        <div className="sidebar-spacer" />
        <div className="sidebar-help">
          <div className="help-icon"><CircleHelp size={18} /></div>
          <div>
            <strong>Need some help?</strong>
            <p>Explore the project workflow.</p>
            <button onClick={() => onNavigate("Project Guide")}>View project guide ↗</button>
          </div>
        </div>
        <div className="user-profile">
          <div className="avatar">ND</div>
          <div className="user-info">
            <strong>Research Workspace</strong>
            <span>ML Researcher</span>
          </div>
          <ChevronDown size={16} className="muted-icon" />
        </div>
      </aside>
    </>
  );
}

function PageHeader({ title, subtitle, onMenu }) {
  return (
    <header className="topbar">
      <button className="icon-button mobile-menu" onClick={onMenu} aria-label="Open menu">
        <Menu size={21} />
      </button>
      <div className="breadcrumbs">
        <span>Workspace</span><span className="crumb-separator">/</span><strong>{title}</strong>
      </div>
      <div className="topbar-actions">
        <div className="environment-pill"><span className="status-dot" /> Research environment</div>
        <button className="icon-button notification-button" aria-label="Notifications">
          <Bell size={19} /><span className="notification-dot" />
        </button>
        <div className="top-avatar">R</div>
      </div>
    </header>
  );
}

function SectionTitle({ eyebrow, title, description, action }) {
  return (
    <div className="section-title-row">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
      {action}
    </div>
  );
}

function MetricCard({ icon: Icon, label, value, description, tone = "blue", status = "Awaiting data" }) {
  return (
    <article className="metric-card">
      <div className="metric-top">
        <div className={`metric-icon ${tone}`}><Icon size={19} /></div>
        <span className="pending-label">{status}</span>
      </div>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-description">{description}</div>
    </article>
  );
}


function Overview({ onNavigate, predictionSummary }) {
  const [bestModel, setBestModel] = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [apiHealth, setApiHealth] = useState(null);
  const [apiLoading, setApiLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;

    fetch("/api/experiments/model-comparison")
      .then((response) => {
        if (!response.ok) {
          throw new Error("Failed to load model metrics");
        }
        return response.json();
      })
      .then((data) => {
        if (!cancelled) {
          setBestModel(data?.best_model ?? null);
        }
      })
      .catch((error) => {
        console.error("Overview model metrics error:", error);
      })
      .finally(() => {
        if (!cancelled) {
          setMetricsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);
  useEffect(() => {
    let cancelled = false;
  
    fetch("/api/health")
      .then((response) => {
        if (!response.ok) {
          throw new Error("Backend health check failed");
        }
        return response.json();
      })
      .then((data) => {
        if (!cancelled) {
          setApiHealth(data);
        }
      })
      .catch((error) => {
        console.error("Backend health error:", error);
  
        if (!cancelled) {
          setApiHealth(null);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setApiLoading(false);
        }
      });
  
    return () => {
      cancelled = true;
    };
  }, []);

  const formatMetric = (value) =>
    Number.isFinite(value)
      ? `${(value * 100).toFixed(2)}%`
      : metricsLoading
        ? "Loading..."
        : "—";
  
  const accuracy = formatMetric(bestModel?.accuracy);
  const precision = formatMetric(bestModel?.precision);
  const recall = formatMetric(bestModel?.recall);
  const f1Score = formatMetric(bestModel?.f1);

  return (
    <>
      <div className="welcome-banner">
        <div className="welcome-content">
          <div className="welcome-tag">
            <Sparkles size={14} /> NETWORK SECURITY ANALYTICS
          </div>
          <h1>See threats before<br className="desktop-break" /> they become incidents.</h1>
          <p>
            Analyze network flows, review machine-learning predictions, and
            compare feature-selection strategies from one workspace.
          </p>
          <button
            className="primary-button"
            onClick={() => onNavigate("Traffic Analysis")}
          >
            <FileSearch size={17} /> Analyze network traffic <span>→</span>
          </button>
        </div>

        <div className="welcome-graphic" aria-hidden="true">
          <div className="orbit orbit-one" />
          <div className="orbit orbit-two" />
          <div className="orbit orbit-three" />
          <div className="orbit-core"><ShieldCheck size={42} /></div>
          <div className="orbit-node node-one"><Activity size={17} /></div>
          <div className="orbit-node node-two"><Network size={17} /></div>
          <div className="orbit-node node-three"><ShieldAlert size={17} /></div>
        </div>
        <div className="banner-decoration" />
      </div>

      <SectionTitle
        eyebrow="LATEST ANALYSIS"
        title="Detection at a glance"
        description={
          predictionSummary
            ? "Results from your latest CSV traffic analysis."
            : "Upload and analyze a supported CSV to see prediction statistics."
        }
        action={
          <span className="subtle-badge">
            <RefreshCw size={13} />
            {predictionSummary ? "Analysis available" : "Awaiting analysis"}
          </span>
        }
      />

      {/* Latest CSV Analysis */}
<div className="metrics-grid">
  <MetricCard
    icon={Network}
    label="Flows analyzed"
    value={
      predictionSummary
        ? predictionSummary.processed.toLocaleString()
        : "—"
    }
    description="Total records successfully processed"
    tone="blue"
    status="Latest analysis"
  />

  <MetricCard
    icon={ShieldCheck}
    label="Benign predictions"
    value={
      predictionSummary
        ? predictionSummary.benign.toLocaleString()
        : "—"
    }
    description="Flows classified as benign"
    tone="green"
    status="Latest analysis"
  />

  <MetricCard
    icon={ShieldAlert}
    label="Attack predictions"
    value={
      predictionSummary
        ? predictionSummary.attacks.toLocaleString()
        : "—"
    }
    description="Flows classified as attacks"
    tone="red"
    status="Latest analysis"
  />
</div>

{/* Model Validation Performance */}
<SectionTitle
  eyebrow="MODEL VALIDATION"
  title="Selected model performance"
  description={
    bestModel
      ? `${bestModel.feature_set} + ${bestModel.model} | ${bestModel.eval_set} validation`
      : "Performance metrics from saved validation results."
  }
/>

<div className="metrics-grid">
  <MetricCard
    icon={Gauge}
    label="Accuracy"
    value={accuracy}
    description="Overall classification correctness"
    tone="blue"
    status="Validation"
  />

  <MetricCard
    icon={CheckCircle2}
    label="Precision"
    value={precision}
    description="How many predicted attacks were correct"
    tone="green"
    status="Validation"
  />

  <MetricCard
    icon={Activity}
    label="Recall"
    value={recall}
    description="How many actual attacks were detected"
    tone="red"
    status="Validation"
  />

  <MetricCard
    icon={BarChart3}
    label="F1-score"
    value={f1Score}
    description="Balance between precision and recall"
    tone="purple"
    status="Validation"
  />
</div>


      <div className="content-grid">
        <section className="panel traffic-panel">
          <div className="panel-heading">
            <div>
              <h3>Traffic classification</h3>
              <p>Benign versus attack predictions</p>
            </div>
            <span className="period-label">
              {predictionSummary
                ? "Latest CSV analysis"
                : "No prediction data"}
            </span>
          </div>

          {predictionSummary && predictionSummary.processed > 0 ? (
            <div style={{ width: "100%", height: 260 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[
                    { category: "Benign", count: predictionSummary.benign },
                    { category: "Attack", count: predictionSummary.attacks },
                  ]}
                >
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="category" />
                  <YAxis allowDecimals={false} />
                  <Tooltip />
                  <Bar
                    dataKey="count"
                    name="Predicted flows"
                    fill="#3b82f6"
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="empty-chart">
              <div className="empty-chart-icon">
                <BarChart3 size={26} />
              </div>
              <strong>Your traffic insights will appear here</strong>
              <p>
                Analyze a supported CSV to populate this chart with actual
                prediction results.
              </p>
              <button
                className="secondary-button"
                onClick={() => onNavigate("Traffic Analysis")}
              >
                Go to traffic analysis <span>→</span>
              </button>
            </div>
          )}
        </section>

        <section className="panel model-panel">
          <div className="panel-heading">
            <div>
              <h3>Active detection model</h3>
              <p>Selected inference pipeline</p>
            </div>
            <span className="model-tag">
              <span className="status-dot" /> Configured
            </span>
          </div>

          <div className="model-name-block">
            <div className="model-emblem">
              <ShieldCheck size={25} />
            </div>
            <div>
            <strong>
  {bestModel
    ? `${bestModel.feature_set} + ${bestModel.model}`
    : metricsLoading
      ? "Loading model..."
      : "Model unavailable"}
</strong>

<p>
  {bestModel
    ? `${bestModel.feature_set} feature selection with ${bestModel.model} ensemble`
    : "Selected inference pipeline"}
</p>
            </div>
          </div>

          <div className="model-detail-row">
  <span>Dataset</span>
  <strong>CICIDS2017</strong>
</div>

<div className="model-detail-row">
  <span>Selected features</span>
  <strong>{bestModel?.n_features ?? "—"}</strong>
</div>

<div className="model-detail-row">
  <span>Inference API</span>
  <span className="pending-inline">
    {apiLoading
      ? "Checking..."
      : apiHealth?.status === "ok" && apiHealth?.model_loaded
        ? "Connected · Model ready"
        : apiHealth?.status === "ok"
          ? "Backend online · Model not loaded"
          : "Unavailable"}
  </span>
</div>

          <button
            className="text-button"
            onClick={() => onNavigate("Model Comparison")}
          >
            Explore model results <span>→</span>
          </button>
        </section>
      </div>

      <section className="panel workflow-panel">
        <div className="panel-heading">
          <div>
            <h3>Research workflow</h3>
            <p>From network data to intrusion predictions</p>
          </div>
          <span className="subtle-badge">CICIDS2017</span>
        </div>

        <div className="workflow-steps">
          <div className="workflow-step">
            <div className="step-number"><Database size={19} /></div>
            <div>
              <strong>01. Data preparation</strong>
              <p>Clean, encode and scale flow features.</p>
            </div>
          </div>

          <div className="step-connector" />

          <div className="workflow-step">
            <div className="step-number">
              <SlidersHorizontal size={19} />
            </div>
            <div>
              <strong>02. Feature selection</strong>
              <p>Compare selectors and the EnFS method.</p>
            </div>
          </div>

          <div className="step-connector" />

          <div className="workflow-step">
            <div className="step-number"><ShieldCheck size={19} /></div>
            <div>
              <strong>03. Ensemble prediction</strong>
              <p>Classify network flows with the saved pipeline.</p>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}


function TrafficAnalysis({ summary, setSummary }) {
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState({ processed: 0, skipped: 0 });

  const BATCH_SIZE = 250;
  const DISPLAY_LIMIT = 100;

  async function analyzeFile() {
    if (!file || isProcessing) return;

    setIsProcessing(true);
    setError("");
    setSummary(null);
    setProgress({ processed: 0, skipped: 0 });

    let processed = 0;
    let skipped = 0;
    let benign = 0;
    let attacks = 0;
    let displayedRows = [];
    let fatalError = "";

    try {
      const schemaResponse = await fetch("/api/schema");

      if (!schemaResponse.ok) {
        throw new Error(`Could not load feature schema (HTTP ${schemaResponse.status}).`);
      }

      const schema = await schemaResponse.json();
      const requiredFeatures = schema.features;

      if (!Array.isArray(requiredFeatures) || requiredFeatures.length !== 78) {
        throw new Error("The API did not return the expected 78-feature schema.");
      }

      await new Promise((resolve, reject) => {
        let headersValidated = false;
        let missingFeatures = [];

        Papa.parse(file, {
          header: true,
          skipEmptyLines: "greedy",
          transformHeader: (header) => header.trim(),

          chunkSize: 1024 * 1024,

          chunk: (chunkResults, parser) => {
            parser.pause();

            const processChunk = async () => {
              try {
                if (chunkResults.errors?.length) {
                  const seriousError = chunkResults.errors.find(
                    (item) => item.code !== "UndetectableDelimiter"
                  );

                  if (seriousError) {
                    throw new Error(
                      `CSV parsing error: ${seriousError.message}`
                    );
                  }
                }

                if (!headersValidated) {
                  const headers = chunkResults.meta.fields || [];
                  missingFeatures = requiredFeatures.filter(
                    (name) => !headers.includes(name)
                  );

                  if (missingFeatures.length) {
                    throw new Error(
                      `Missing ${missingFeatures.length} required feature(s): ` +
                      missingFeatures.slice(0, 10).join(", ") +
                      (missingFeatures.length > 10 ? ", ..." : "")
                    );
                  }

                  headersValidated = true;
                }

                const rows = chunkResults.data || [];

                for (
                  let start = 0;
                  start < rows.length;
                  start += BATCH_SIZE
                ) {
                  const sourceBatch = rows.slice(start, start + BATCH_SIZE);
                  const validRecords = [];

                  for (const row of sourceBatch) {
                    const features = {};
                    let valid = true;

                    for (const name of requiredFeatures) {
                      const rawValue = row[name];

                      if (
                        rawValue === undefined ||
                        String(rawValue).trim() === ""
                      ) {
                        valid = false;
                        break;
                      }

                      const value = Number(rawValue);

                      if (!Number.isFinite(value)) {
                        valid = false;
                        break;
                      }

                      features[name] = value;
                    }

                    if (valid) {
                      validRecords.push({
                        features,
                        sourceLabel:
                          row.Label ??
                          row["Label_binary"] ??
                          row["Label_original"] ??
                          "",
                      });
                    } else {
                      skipped++;
                    }
                  }

                  if (!validRecords.length) {
                    setProgress({ processed, skipped });
                    continue;
                  }

                  const response = await fetch("/api/predict", {
                    method: "POST",
                    headers: {
                      "Content-Type": "application/json",
                    },
                    body: JSON.stringify({
                      records: validRecords.map(({ features }) => ({
                        features,
                      })),
                    }),
                  });

                  if (!response.ok) {
                    let detail = `HTTP ${response.status}`;

                    try {
                      const body = await response.json();
                      detail = body.detail || detail;
                    } catch {
                      // Keep the HTTP status if the response isn't JSON.
                    }

                    throw new Error(`Prediction request failed: ${detail}`);
                  }

                  const body = await response.json();

                  if (
                    !Array.isArray(body.predictions) ||
                    body.predictions.length !== validRecords.length
                  ) {
                    throw new Error(
                      "The API returned an unexpected number of predictions."
                    );
                  }

                  body.predictions.forEach((prediction, index) => {
                    if (
                      prediction.prediction !== "Benign" &&
                      prediction.prediction !== "Attack"
                    ) {
                      throw new Error("The API returned an unknown prediction class.");
                    }

                    if (prediction.prediction === "Benign") benign++;
                    else attacks++;

                    if (displayedRows.length < DISPLAY_LIMIT) {
                      displayedRows.push({
                        rowNumber: processed + index + 1,
                        prediction: prediction.prediction,
                        probability: prediction.attack_probability,
                        label: validRecords[index].sourceLabel,
                      });
                    }
                  });

                  processed += body.predictions.length;

                  setProgress({ processed, skipped });
                  setSummary({
                    processed,
                    skipped,
                    benign,
                    attacks,
                    rows: [...displayedRows],
                  });
                }
              } catch (err) {
                fatalError = err.message || "CSV analysis failed.";
                parser.abort();
                reject(err);
                return;
              }

              parser.resume();
            };

            processChunk();
          },

          complete: () => {
            if (fatalError) {
              reject(new Error(fatalError));
              return;
            }

            if (!headersValidated) {
              reject(new Error("The CSV is empty or has no readable header row."));
              return;
            }

            resolve();
          },

          error: (err) => {
            reject(new Error(err.message || "Could not read the CSV file."));
          },
        });
      });

      setSummary({
        processed,
        skipped,
        benign,
        attacks,
        rows: displayedRows,
      });
    } catch (err) {
      setError(err.message || "An unexpected error occurred.");
    } finally {
      setIsProcessing(false);
    }
  }

  function selectFile(selected) {
    if (!selected) return;

    if (!selected.name.toLowerCase().endsWith(".csv")) {
      setError("Please select a CSV file.");
      return;
    }

    setFile(selected);
    setError("");
    setSummary(null);
    setProgress({ processed: 0, skipped: 0 });
  }

  return (
    <>
      <SectionTitle
        eyebrow="TRAFFIC INTELLIGENCE"
        title="Traffic Analysis"
        description="Upload CICIDS2017-compatible network flows and classify them using the saved RF + Ens_DT pipeline."
      />

      <div className="notice-box">
        <CircleHelp size={19} />
        <div>
          <strong>Model-backed CSV analysis</strong>
          <p>
            The application validates the required 78 numeric features and
            sends valid records to your local prediction API in batches.
            Predictions are model outputs, not a guarantee that traffic is safe.
          </p>
        </div>
      </div>

      <section className="panel upload-panel">
        <div className="panel-heading">
          <div>
            <h3>Upload network-flow data</h3>
            <p>Choose a CSV containing the trained model's expected features.</p>
          </div>
          <div className="upload-heading-icon"><FileUp size={21} /></div>
        </div>

        <label
          className={`dropzone ${dragging ? "dropzone-dragging" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            selectFile(event.dataTransfer.files?.[0]);
          }}
        >
          <input
            type="file"
            accept=".csv,text/csv"
            onChange={(event) => selectFile(event.target.files?.[0] || null)}
          />
          <div className="upload-icon"><FileUp size={25} /></div>
          <strong>{file ? file.name : "Drop your CSV file here"}</strong>
          <p>
            {file
              ? `${(file.size / 1024 / 1024).toFixed(2)} MB · Ready to analyze`
              : "or click to browse your computer"}
          </p>
          <span className="file-format">CSV FILES ONLY</span>
        </label>

        {file && (
          <div className="selected-file">
            <div className="selected-file-left">
              <CheckCircle2 size={18} />
              <div>
                <strong>{file.name}</strong>
                <span>Selected locally; processing starts when you analyze.</span>
              </div>
            </div>
            <button
              className="icon-button"
              disabled={isProcessing}
              onClick={() => {
                setFile(null);
                setSummary(null);
                setError("");
                setProgress({ processed: 0, skipped: 0 });
              }}
              aria-label="Remove selected file"
            >
              <X size={18} />
            </button>
          </div>
        )}

        <div className="requirements">
          <h4>Before you analyze</h4>
          <ul>
            <li>The CSV must include all 78 expected feature columns.</li>
            <li>Feature names are matched after trimming surrounding whitespace.</li>
            <li>Rows with missing or non-numeric feature values are skipped.</li>
            <li>Labels are optional and are not used as prediction features.</li>
          </ul>
        </div>

        {error && (
          <div className="notice-box" role="alert">
            <CircleHelp size={19} />
            <div>
              <strong>Analysis could not complete</strong>
              <p>{error}</p>
            </div>
          </div>
        )}

        <button
          className="primary-button"
          disabled={!file || isProcessing}
          onClick={analyzeFile}
        >
          {isProcessing ? (
            <><RefreshCw size={17} /> Analyzing CSV…</>
          ) : (
            <><Sparkles size={17} /> Analyze network traffic</>
          )}
        </button>

        {(isProcessing || summary) && (
          <section className="analysis-results">
            <div className="panel-heading">
              <div>
                <h3>Prediction results</h3>
                <p>
                  {isProcessing
                    ? "Processing the file in batches…"
                    : "Analysis finished."}
                </p>
              </div>
              {isProcessing && <RefreshCw size={18} />}
            </div>

            <div className="metrics-grid">
              <MetricCard
                icon={Activity}
                label="Flows analyzed"
                value={progress.processed.toLocaleString()}
                description="Valid records sent to the model"
              />
              <MetricCard
                icon={ShieldCheck}
                label="Benign predictions"
                value={(summary?.benign ?? 0).toLocaleString()}
                description="Classified as Benign"
                tone="green"
              />
              <MetricCard
                icon={ShieldAlert}
                label="Attack predictions"
                value={(summary?.attacks ?? 0).toLocaleString()}
                description="Classified as Attack"
                tone="red"
              />
              <MetricCard
                icon={Database}
                label="Skipped rows"
                value={progress.skipped.toLocaleString()}
                description="Missing or invalid feature values"
                tone="purple"
              />
            </div>

            {summary?.processed > 0 && (
  <>
    <div className="model-detail-row">
      <span>Predicted attack share</span>
      <strong>
        {((summary.attacks / summary.processed) * 100).toFixed(2)}%
      </strong>
    </div>

    <div className="model-detail-row">
      <span>Predicted benign share</span>
      <strong>
        {((summary.benign / summary.processed) * 100).toFixed(2)}%
      </strong>
    </div>

    <div className="distribution-section">
      <div className="distribution-heading">
        <strong>Traffic prediction distribution</strong>
        <span>{summary.processed.toLocaleString()} flows</span>
      </div>

      <div
        className="distribution-bar"
        role="img"
        aria-label={`Benign: ${summary.benign} flows, Attack: ${summary.attacks} flows`}
      >
        <div
          className="distribution-benign"
          style={{
            width: `${(summary.benign / summary.processed) * 100}%`,
          }}
        />

        <div
          className="distribution-attack"
          style={{
            width: `${(summary.attacks / summary.processed) * 100}%`,
          }}
        />
      </div>

      <div className="distribution-legend">
        <span>
          <span className="legend-dot benign-dot" />
          Benign: {summary.benign.toLocaleString()}
        </span>

        <span>
          <span className="legend-dot attack-dot" />
          Attack: {summary.attacks.toLocaleString()}
        </span>
      </div>
    </div>

    <p className="method-footnote">
      Showing up to {DISPLAY_LIMIT} predictions below. Attack and benign
      shares represent the model's classifications, not measured accuracy.
    </p>

    <div className="prediction-actions">
      <button
        type="button"
        className="download-results-button"
        onClick={() => {
          const headers = [
            "Row",
            "Prediction",
            "Attack Probability",
            "CSV Label",
          ];

          const csvRows = summary.rows.map((row) => [
            row.rowNumber,
            row.prediction,
            typeof row.probability === "number"
              ? (row.probability * 100).toFixed(2) + "%"
              : "Not available",
            row.label ?? "",
          ]);

          const escapeCsvValue = (value) =>
            `"${String(value ?? "").replace(/"/g, '""')}"`;

          const csvContent = [
            headers,
            ...csvRows,
          ]
            .map((row) => row.map(escapeCsvValue).join(","))
            .join("\n");

          const blob = new Blob([csvContent], {
            type: "text/csv;charset=utf-8;",
          });

          const url = URL.createObjectURL(blob);
          const link = document.createElement("a");

          link.href = url;
          link.download = "netsentinel_predictions.csv";
          document.body.appendChild(link);
          link.click();
          document.body.removeChild(link);

          URL.revokeObjectURL(url);
        }}
      >
        <FileUp size={16} />
        Download displayed predictions (up to {DISPLAY_LIMIT})
      </button>
    </div>

    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Row</th>
            <th>Prediction</th>
            <th>Attack probability</th>
            <th>CSV label (if present)</th>
          </tr>
        </thead>

        <tbody>
          {summary.rows.map((row) => (
            <tr key={row.rowNumber}>
              <td>{row.rowNumber}</td>

              <td>
                <span
                  className={
                    row.prediction === "Attack"
                      ? "result-attack"
                      : "result-benign"
                  }
                >
                  {row.prediction}
                </span>
              </td>

              <td>
                {typeof row.probability === "number"
                  ? `${(row.probability * 100).toFixed(2)}%`
                  : "Not available"}
              </td>

              <td>{row.label || "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  </>
)}
          </section>
        )}
      </section>
    </>
  );
}



function ModelComparison({ onNavigate }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [featureSet, setFeatureSet] = useState("RF");

  useEffect(() => {
    let cancelled = false;

    async function loadResults() {
      try {
        setLoading(true);
        setError("");

        const response = await fetch("/api/experiments/model-comparison");
        if (!response.ok) {
          throw new Error(`API request failed (${response.status})`);
        }

        const result = await response.json();
        if (!cancelled) setData(result);
      } catch (err) {
        if (!cancelled) {
          setError(err.message || "Unable to load experiment results.");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadResults();
    return () => {
      cancelled = true;
    };
  }, []);

  const best = data?.best_model;

  const chartData = (data?.metrics || [])
    .filter(
      (item) =>
        item.eval_set === "val30" &&
        item.feature_set === featureSet
    )
    .map((item) => ({
      name: `${item.model}${item.stage === "ensemble" ? " (Ens)" : ""}`,
      accuracy: Number((item.accuracy * 100).toFixed(2)),
      f1: Number((item.f1 * 100).toFixed(2)),
      stage: item.stage,
    }));

  const percent = (value) =>
    Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : "—";

  return (
    <>
      <SectionTitle
        eyebrow="MODEL EVALUATION"
        title="Model Comparison"
        description="Compare individual classifiers and ensemble methods using saved validation results."
      />

      {loading && (
        <div className="notice-box">
          <RefreshCw size={19} />
          <div>
            <strong>Loading experiment results</strong>
            <p>Fetching saved metrics from the FastAPI backend.</p>
          </div>
        </div>
      )}

      {error && (
        <div className="notice-box" role="alert">
          <CircleHelp size={19} />
          <div>
            <strong>Could not load experiment results</strong>
            <p>{error}</p>
            <button
              className="text-button"
              onClick={() => {
                setData(null);
                setLoading(true);
                setError("");
                fetch("/api/experiments/model-comparison")
                  .then((response) => {
                    if (!response.ok) {
                      throw new Error(`API request failed (${response.status})`);
                    }
                    return response.json();
                  })
                  .then(setData)
                  .catch((err) => setError(err.message))
                  .finally(() => setLoading(false));
              }}
            >
              Retry
            </button>
          </div>
        </div>
      )}

      {best && (
        <>
          <div className="notice-box">
            <CheckCircle2 size={19} />
            <div>
              <strong>{data.experiment} · {data.evaluation}</strong>
              <p>
                Results are from the validation set, not the final test set.
                {` ${data.metrics.length} metric records loaded.`}
              </p>
            </div>
          </div>

          <div className="metrics-grid comparison-metrics">
            <MetricCard
              icon={Gauge}
              label="Accuracy"
              value={percent(best.accuracy)}
              description="Best validation-selected pipeline"
              tone="blue"
              status="Validation"
            />
            <MetricCard
              icon={ArrowUpRight}
              label="Precision"
              value={percent(best.precision)}
              description="Positive predictions that were correct"
              tone="green"
              status="Validation"
            />
            <MetricCard
              icon={ArrowDownRight}
              label="Recall"
              value={percent(best.recall)}
              description="Actual attacks detected"
              tone="purple"
              status="Validation"
            />
            <MetricCard
              icon={Activity}
              label="F1 score"
              value={percent(best.f1)}
              description="Balance of precision and recall"
              tone="red"
              status="Validation"
            />
          </div>

          <section className="panel comparison-panel">
            <div className="panel-heading">
              <div>
                <h3>Algorithm performance</h3>
                <p>Accuracy and F1 score across saved validation results</p>
              </div>
              <BarChart3 size={20} className="muted-icon" />
            </div>

            <label htmlFor="comparison-feature-set">Feature set: </label>
            <select
              id="comparison-feature-set"
              value={featureSet}
              onChange={(event) => setFeatureSet(event.target.value)}
            >
              <option value="FULL">FULL (78 features)</option>
              <option value="RF">Random Forest (20 features)</option>
              <option value="MutInfo">Mutual Information (20 features)</option>
              <option value="EnFS">EnFS (20 features)</option>
            </select>

            {chartData.length > 0 ? (
              <div style={{ width: "100%", height: 360, marginTop: 20 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={chartData}
                    margin={{ top: 10, right: 15, left: 0, bottom: 65 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="name"
                      angle={-35}
                      textAnchor="end"
                      interval={0}
                      height={85}
                      tick={{ fontSize: 11 }}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tickFormatter={(value) => `${value}%`}
                    />
                    <Tooltip formatter={(value) => `${value}%`} />
                    <Bar dataKey="accuracy" name="Accuracy" fill="#3978d4" />
                    <Bar dataKey="f1" name="F1 score" fill="#21a179" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p>No validation metrics are available for this feature set.</p>
            )}
          </section>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Best validation-selected pipeline</h3>
                <p>Selected using the experiment's validation-based ranking rule</p>
              </div>
              <span className="subtle-badge">Validation</span>
            </div>

            <div className="model-name-block">
              <div className="model-emblem">
                <ShieldCheck size={25} />
              </div>
              <div>
                <strong>{best.feature_set} + {best.model}</strong>
                <p>
                  {best.stage === "ensemble" ? "Ensemble model" : "Individual classifier"}
                  {" · "}{best.n_features} selected features
                </p>
              </div>
            </div>

            <div className="model-detail-row">
              <span>Evaluation rows</span>
              <strong>{best.n_eval.toLocaleString()}</strong>
            </div>
            <div className="model-detail-row">
              <span>ROC-AUC</span>
              <strong>{percent(best.roc_auc)}</strong>
            </div>
            <div className="model-detail-row">
              <span>False-positive rate</span>
              <strong>{percent(best.fpr)}</strong>
            </div>
            <div className="model-detail-row">
              <span>True positives / false negatives</span>
              <strong>{best.tp} / {best.fn}</strong>
            </div>
          </section>

          <button
            className="text-button"
            onClick={() => onNavigate("Feature Selection")}
          >
            Review feature-selection methods <span>→</span>
          </button>
        </>
      )}
    </>
  );
}

function FeatureSelection() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedSet, setSelectedSet] = useState("EnFS");

  useEffect(() => {
    let cancelled = false;

    async function loadFeatureSets() {
      try {
        setLoading(true);
        setError("");

        const response = await fetch("/api/experiments/feature-selection");
        if (!response.ok) {
          throw new Error(`API request failed (${response.status})`);
        }

        const result = await response.json();
        if (!cancelled) setData(result);
      } catch (err) {
        if (!cancelled) {
          setError(err.message || "Unable to load feature-selection results.");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadFeatureSets();
    return () => {
      cancelled = true;
    };
  }, []);

  const selected = data?.feature_sets?.[selectedSet];

  return (
    <>
      <SectionTitle
        eyebrow="FEATURE ENGINEERING"
        title="Feature Selection"
        description="Explore the implemented selection methods and inspect the actual feature sets produced by the experiment."
      />

      {loading && (
        <div className="notice-box">
          <RefreshCw size={19} />
          <div>
            <strong>Loading feature-selection results</strong>
            <p>Fetching feature sets from the FastAPI backend.</p>
          </div>
        </div>
      )}

      {error && (
        <div className="notice-box" role="alert">
          <CircleHelp size={19} />
          <div>
            <strong>Could not load feature-selection results</strong>
            <p>{error}</p>
          </div>
        </div>
      )}

      {data && (
        <>
          <div className="feature-intro">
            <div className="feature-intro-icon">
              <SlidersHorizontal size={24} />
            </div>
            <div>
              <h3>Ensemble Feature Selection (EnFS)</h3>
              <p>
                The implemented EnFS rule combines votes from eight selectors.
                Features meeting the five-out-of-eight threshold are selected.
              </p>
            </div>
            <div className="feature-count">
              <strong>08</strong>
              <span>SELECTORS</span>
            </div>
          </div>

          <div className="method-grid">
            {methods.map((method, index) => (
              <article className="method-card" key={method}>
                <div className="method-index">
                  {String(index + 1).padStart(2, "0")}
                </div>
                <div className="method-symbol">
                  <SlidersHorizontal size={18} />
                </div>
                <h3>{method}</h3>
                <p>
                  {method === "Random Forest"
                    ? "Ranks features by their importance in a tree-based model."
                    : method === "Mutual Information"
                    ? "Measures dependency between a feature and the target."
                    : method === "RFE"
                    ? "Recursively removes features to identify a useful subset."
                    : method === "LASSO"
                    ? "Uses L1 regularization to encourage sparse feature weights."
                    : method === "ANOVA"
                    ? "Scores feature differences across target classes."
                    : method === "Chi-Square"
                    ? "Tests feature-target dependence using chi-square statistics."
                    : method === "Pearson Correlation"
                    ? "Measures linear correlation with the target."
                    : "Uses L1-regularized logistic regression to select informative features."}
                </p>
              </article>
            ))}
          </div>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Experiment feature sets</h3>
                <p>Feature counts returned by the backend</p>
              </div>
            </div>

            <div className="metrics-grid">
              {Object.entries(data.feature_sets).map(([name, featureSet]) => (
                <button
                  type="button"
                  className="metric-card"
                  key={name}
                  onClick={() => setSelectedSet(name)}
                  aria-pressed={selectedSet === name}
                >
                  <div className="metric-label">{name}</div>
                  <div className="metric-value">{featureSet.count}</div>
                  <div className="metric-description">
                    {selectedSet === name ? "Selected feature set" : "Click to inspect"}
                  </div>
                </button>
              ))}
            </div>

            <div className="panel-heading" style={{ marginTop: 24 }}>
              <div>
                <h3>{selectedSet} selected features</h3>
                <p>
                  {selected?.count ?? 0} features in this experiment's saved feature set
                </p>
              </div>
            </div>

            {selected && (
              <ol className="feature-list">
                {selected.features.map((feature, index) => (
                  <li key={`${feature}-${index}`}>{feature}</li>
                ))}
              </ol>
            )}
          </section>

          <section className="panel enfs-panel">
            <div className="panel-heading">
              <div>
                <h3>EnFS voting rule</h3>
                <p>Implemented feature-selection threshold</p>
              </div>
              <span className="subtle-badge">5 / 8 votes</span>
            </div>
            <p>
              {typeof data.enfs_rule === "string"
                ? data.enfs_rule
                : JSON.stringify(data.enfs_rule)}
            </p>
            <p className="method-footnote">
              Research note: SFPR has not been reproduced because the paper
              does not provide enough detail to implement it faithfully.
            </p>
          </section>
        </>
      )}
    </>
  );
}

function SystemStatus() {
  const [health, setHealth] = useState(null);
  const [experimentAvailable, setExperimentAvailable] = useState(null);
  const [loading, setLoading] = useState(false);
  const [lastChecked, setLastChecked] = useState(null);
  const [error, setError] = useState("");

  async function checkStatus() {
    setLoading(true);
    setError("");

    try {
      const [healthResponse, experimentResponse] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/experiments/model-comparison"),
      ]);

      if (!healthResponse.ok) {
        throw new Error("Backend health check failed.");
      }

      const healthData = await healthResponse.json();

      setHealth(healthData);
      setExperimentAvailable(experimentResponse.ok);
      setLastChecked(new Date().toLocaleTimeString());
    } catch (err) {
      setHealth(null);
      setExperimentAvailable(false);
      setError(err.message || "Unable to connect to the backend.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    checkStatus();
  }, []);

  const apiOnline = health?.status === "ok";
  const modelLoaded = health?.model_loaded === true;

  return (
    <div>
      <section className="panel">
        <div className="panel-heading">
          <div>
            <h3>System Health</h3>
            <p>Live checks of the NetSentinel backend and ML resources.</p>
          </div>

          <button
            className="secondary-button"
            onClick={checkStatus}
            disabled={loading}
          >
            <RefreshCw size={14} />
            {loading ? "Checking..." : "Refresh"}
          </button>
        </div>

        <div className="system-status-list">
          <div className="system-status-row">
            <div>
              <strong>Backend API</strong>
              <p>FastAPI service connection</p>
            </div>
            <span className={apiOnline ? "system-online" : "system-offline"}>
              {apiOnline ? "Online" : "Offline"}
            </span>
          </div>

          <div className="system-status-row">
            <div>
              <strong>Machine Learning Model</strong>
              <p>Prediction model loading status</p>
            </div>
            <span className={modelLoaded ? "system-online" : "system-offline"}>
              {modelLoaded ? "Loaded" : "Not loaded"}
            </span>
          </div>

          <div className="system-status-row">
            <div>
              <strong>Experiment Results</strong>
              <p>Model comparison results availability</p>
            </div>
            <span className={experimentAvailable ? "system-online" : "system-offline"}>
              {experimentAvailable ? "Available" : "Unavailable"}
            </span>
          </div>

          <div className="system-status-row">
            <div>
              <strong>Live Packet Capture</strong>
              <p>Real-time network traffic monitoring</p>
            </div>
            <span className="system-pending">Not integrated</span>
          </div>
        </div>

        {error && <p className="system-error">{error}</p>}

        {lastChecked && (
          <p className="system-last-checked">
            Last checked: {lastChecked}
          </p>
        )}
      </section>
    </div>
  );
}

function PlaceholderPage({ title }) {
  return (
    <section className="panel placeholder-page">
      <div className="empty-chart-icon"><Settings size={26} /></div>
      <h2>{title}</h2>
      <p>This section is planned for a later stage. The existing machine-learning backend remains separate and unchanged.</p>
    </section>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [predictionSummary, setPredictionSummary] = useState(null);

  const pageContent = {
    Overview: (
      <Overview
        onNavigate={setActivePage}
        predictionSummary={predictionSummary}
      />
    ),
    
    "Traffic Analysis": (
      <TrafficAnalysis
        summary={predictionSummary}
        setSummary={setPredictionSummary}
      />
    ),
    "Model Comparison": <ModelComparison onNavigate={setActivePage} />,
    "Feature Selection": <FeatureSelection />,
    "System Status": <SystemStatus />,
    Settings: <PlaceholderPage title="Settings" />,
    "Project Guide": <PlaceholderPage title="Project Guide" />,
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        open={mobileOpen}
        onClose={() => setMobileOpen(false)}
      />
      <main className="main-area">
        <PageHeader title={activePage} onMenu={() => setMobileOpen(true)} />
        <div className="page-content">
          {pageContent[activePage] || <PlaceholderPage title={activePage} />}
          <footer className="page-footer">
            <span>NetSentinel <span className="footer-separator">·</span> CICIDS2017 research project</span>
            <span><span className="footer-status-dot" /> Local research workspace</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
