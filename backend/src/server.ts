import path from "path";
import express, { Request, Response } from "express";
import cors from "cors";
import dotenv from "dotenv";
import multer from "multer";
import { createClient } from "@supabase/supabase-js";

dotenv.config();

const app = express();
const PORT = process.env.PORT || 4000;

app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, "../public")));

const supabaseUrl = process.env.SUPABASE_URL;
const supabaseKey = process.env.SUPABASE_SECRET_KEY;

if (!supabaseUrl || !supabaseKey) {
  console.error("Missing SUPABASE_URL or SUPABASE_SECRET_KEY in .env");
  process.exit(1);
}

const supabase = createClient(supabaseUrl, supabaseKey);
const upload = multer({ storage: multer.memoryStorage() });

// 1. Health check
app.get("/api/health", (_req: Request, res: Response) => {
  res.json({ status: "ok", service: "road-health-backend" });
});

// 2. Get all detections (optional filters: ?severity=HIGH&status=OPEN)
app.get("/api/detections", async (req: Request, res: Response) => {
  try {
    let query = supabase
      .from("detections")
      .select("*")
      .order("created_at", { ascending: false });

    if (typeof req.query.severity === "string") {
      query = query.eq("severity", req.query.severity.toUpperCase());
    }
    if (typeof req.query.status === "string") {
      query = query.eq("status", req.query.status.toUpperCase());
    }

    const { data, error } = await query;
    if (error) throw error;

    res.json({ count: data?.length ?? 0, detections: data ?? [] });
  } catch (err: any) {
    res.status(500).json({ error: err.message || "Failed to fetch detections" });
  }
});

// 3. Log a new pothole detection (accepts multipart/form-data with image OR plain JSON)
app.post(
  "/api/detections",
  upload.single("image"),
  async (req: Request, res: Response) => {
    try {
      const lat = Number(req.body.lat);
      const lng = Number(req.body.lng);
      const road_name = String(req.body.road_name || "23rd Cross Road, Bengaluru");
      const severity = String(req.body.severity || "MEDIUM").toUpperCase();
      const confidence = req.body.confidence ? Number(req.body.confidence) : null;
      const bbox_area_ratio = req.body.bbox_area_ratio
        ? Number(req.body.bbox_area_ratio)
        : null;
      const accel_z = req.body.accel_z ? Number(req.body.accel_z) : null;

      if (Number.isNaN(lat) || Number.isNaN(lng)) {
        res.status(400).json({ error: "Valid numeric lat and lng are required" });
        return;
      }

      let image_url: string | null = req.body.image_url || null;

      // Upload image buffer to Supabase Storage bucket "potholes" if provided
      if (req.file) {
        const fileName = `pothole_${Date.now()}_${Math.round(Math.random() * 1e5)}.jpg`;
        const { error: uploadError } = await supabase.storage
          .from("potholes")
          .upload(fileName, req.file.buffer, {
            contentType: req.file.mimetype || "image/jpeg",
            upsert: false,
          });

        if (uploadError) throw uploadError;

        const { data: publicUrlData } = supabase.storage
          .from("potholes")
          .getPublicUrl(fileName);

        image_url = publicUrlData.publicUrl;
      }

      const { data, error } = await supabase
        .from("detections")
        .insert([
          {
            lat,
            lng,
            road_name,
            severity,
            confidence,
            bbox_area_ratio,
            accel_z,
            image_url,
            status: "OPEN",
          },
        ])
        .select()
        .single();

      if (error) throw error;

      res.status(201).json({ message: "Detection logged", detection: data });
    } catch (err: any) {
      res.status(500).json({ error: err.message || "Failed to log detection" });
    }
  }
);

// 4. Update repair status (Authority Portal: OPEN | IN_PROGRESS | FIXED)
app.patch("/api/detections/:id", async (req: Request, res: Response) => {
  try {
    const rawId = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
    const id = Number(rawId);
    const status = String(req.body.status || "").toUpperCase();

    if (Number.isNaN(id) || !["OPEN", "IN_PROGRESS", "FIXED"].includes(status)) {
      res.status(400).json({ error: "Invalid id or status" });
      return;
    }

    const { data, error } = await supabase
      .from("detections")
      .update({ status })
      .eq("id", id)
      .select()
      .single();

    if (error) throw error;

    res.json({ message: "Status updated", detection: data });
  } catch (err: any) {
    res.status(500).json({ error: err.message || "Failed to update status" });
  }
});

// 5. Road Health Summary & Baseline PCI Lifespan Calculation
app.get("/api/road-health-summary", async (_req: Request, res: Response) => {
  try {
    const { data, error } = await supabase
      .from("detections")
      .select("*")
      .neq("status", "FIXED");

    if (error) throw error;

    const grouped: Record<string, { high: number; medium: number; low: number; total: number }> = {};

    for (const row of data ?? []) {
      const road = row.road_name || "Unknown Road";
      if (!grouped[road]) {
        grouped[road] = { high: 0, medium: 0, low: 0, total: 0 };
      }
      grouped[road].total += 1;
      if (row.severity === "HIGH") grouped[road].high += 1;
      else if (row.severity === "MEDIUM") grouped[road].medium += 1;
      else grouped[road].low += 1;
    }

    const summary = Object.entries(grouped).map(([road_name, counts]) => {
      // Pavement Condition Index (PCI): starts at 100, deducts weighted severity penalties
      const penalty = counts.high * 12 + counts.medium * 6 + counts.low * 2;
      const pci_score = Math.max(0, 100 - penalty);
      const condition =
        pci_score >= 75 ? "GOOD" : pci_score >= 45 ? "FAIR" : "POOR";
      const low_clearance_safe = counts.high === 0 && pci_score >= 60;
      const estimated_months_left = Math.max(1, Math.round((pci_score / 100) * 36));

      return {
        road_name,
        ...counts,
        pci_score,
        condition,
        low_clearance_safe,
        estimated_months_left,
      };
    });

    res.json({ roads: summary });
  } catch (err: any) {
    res.status(500).json({ error: err.message || "Failed to compute summary" });
  }
});

app.listen(PORT, () => {
  console.log(`Backend running on http://localhost:${PORT}`);
});