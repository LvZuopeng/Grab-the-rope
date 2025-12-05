import React, { useEffect, useRef, useState } from 'react';
import p5 from 'p5';
import { 
  ImageSegmenter, 
  FilesetResolver, 
  ImageSegmenterResult,
  HandLandmarker,
  HandLandmarkerResult
} from '@mediapipe/tasks-vision';

// --- Physics Classes ---

class VerletPoint {
  x: number;
  y: number;
  oldx: number;
  oldy: number;
  radius: number;
  isLocked: boolean = false;
  mass: number = 1;
  ropeId: number; // To identify which rope this point belongs to

  constructor(x: number, y: number, radius: number, ropeId: number = -1) {
    this.x = x;
    this.y = y;
    this.oldx = x;
    this.oldy = y;
    this.radius = radius;
    this.ropeId = ropeId;
  }

  update(width: number, height: number, gravity: number, friction: number) {
    if (this.isLocked) return;

    const vx = (this.x - this.oldx) * friction; // Damping/Friction
    const vy = (this.y - this.oldy) * friction;

    this.oldx = this.x;
    this.oldy = this.y;

    this.x += vx;
    this.y += vy;
    
    // Gravity (UPWARDS if gravity is positive in this context)
    this.y -= gravity; 

    // Constraints (Walls)
    const margin = this.radius;
    
    // Floor (Bottom)
    if (this.y > height - margin) {
      this.y = height - margin;
      this.oldy = this.y + vy * 0.5; // Bounce slightly
    }
    // Ceiling (Top) - Ropes float here
    if (this.y < margin) {
      this.y = margin;
      this.oldy = this.y + vy * 0.5;
    }
    // Left
    if (this.x < margin) {
      this.x = margin;
      this.oldx = this.x + vx * 0.5;
    }
    // Right
    if (this.x > width - margin) {
      this.x = width - margin;
      this.oldx = this.x + vx * 0.5;
    }
  }

  setPosition(x: number, y: number) {
    this.x = x;
    this.y = y;
    this.oldx = x;
    this.oldy = y; // Reset velocity
  }
}

class Stick {
  p1: VerletPoint;
  p2: VerletPoint;
  length: number;
  stiffness: number = 0.5; // Lower is stretchier

  constructor(p1: VerletPoint, p2: VerletPoint, length?: number) {
    this.p1 = p1;
    this.p2 = p2;
    this.length = length || Math.hypot(p1.x - p2.x, p1.y - p2.y);
  }

  update() {
    const dx = this.p2.x - this.p1.x;
    const dy = this.p2.y - this.p1.y;
    const dist = Math.sqrt(dx * dx + dy * dy);
    
    if (dist === 0) return;

    const diff = this.length - dist;
    const percent = (diff / dist) * 0.5; // 0.5 to share the movement equally
    
    const offsetX = dx * percent;
    const offsetY = dy * percent;

    if (!this.p1.isLocked) {
      this.p1.x -= offsetX;
      this.p1.y -= offsetY;
    }
    if (!this.p2.isLocked) {
      this.p2.x += offsetX;
      this.p2.y += offsetY;
    }
  }
}

class Rope {
  points: VerletPoint[] = [];
  sticks: Stick[] = [];
  color: p5.Color;
  id: number;

  constructor(p: p5, startX: number, startY: number, segments: number, segmentLen: number, thickness: number, color: p5.Color, id: number) {
    this.color = color;
    this.id = id;
    for (let i = 0; i < segments; i++) {
      // Create points with a wave offset for zig-zag effect
      const offsetX = Math.sin(i * 0.5) * 20; 
      this.points.push(new VerletPoint(startX + offsetX, startY + i * segmentLen, thickness / 2, id));
    }
    for (let i = 0; i < segments - 1; i++) {
      this.sticks.push(new Stick(this.points[i], this.points[i + 1]));
    }
  }

  update(width: number, height: number, gravity: number, friction: number) {
    for (const point of this.points) {
      point.update(width, height, gravity, friction);
    }
    // Iterate sticks multiple times for stiffness
    for (let i = 0; i < 3; i++) {
        for (const stick of this.sticks) {
        stick.update();
        }
    }
  }

  draw(p: p5) {
    p.stroke(this.color);
    p.strokeWeight(this.points[0].radius * 2);
    p.noFill();
    p.strokeJoin(p.ROUND);
    p.strokeCap(p.ROUND);
    p.beginShape();
    for (const point of this.points) {
      p.vertex(point.x, point.y);
    }
    p.endShape();
  }
}

const BodyOutlineSketch: React.FC = () => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [isLoaded, setIsLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    let myP5: p5 | null = null;
    let imageSegmenter: ImageSegmenter | null = null;
    let handLandmarker: HandLandmarker | null = null;
    let video: p5.MediaElement | null = null;
    let lastVideoTime = -1;
    let segmentationResult: ImageSegmenterResult | null = null;
    let handLandmarkerResult: HandLandmarkerResult | null = null;
    let canvasWidth = window.innerWidth;
    let canvasHeight = window.innerHeight;

    // Physics World
    const ropes: Rope[] = [];
    let allPoints: VerletPoint[] = [];

    const CONFIG = {
      segWidth: 160,
      segHeight: 120,
      strokeColor: [100, 255, 218],
      strokeWeight: 15, // Matched to rope thickness for visual consistency
      scanStride: 1,
      ropeCount: 12,
      ropeSegments: 15,
      ropeThickness: 15, // Thick lines
      gravity: 0.15, // Upward gravity strength
      friction: 0.85, // Damping factor (lower = more damping/quicker settle)
    };

    const setupAI = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.2/wasm"
        );
        
        // 1. Image Segmenter
        imageSegmenter = await ImageSegmenter.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          outputCategoryMask: false,
          outputConfidenceMasks: true,
        });

        // 2. Hand Landmarker
        handLandmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
              delegate: "GPU"
            },
            runningMode: "VIDEO",
            numHands: 2
        });
        
        setIsLoaded(true);
      } catch (err) {
        console.error(err);
        setError("Failed to load AI models");
      }
    };

    // --- Physics Utilities ---

    const resolveCollisions = () => {
        // Higher iterations for stiffer, non-tunneling collisions
        const iterations = 5; 
        
        for (let k = 0; k < iterations; k++) {
            for (let i = 0; i < allPoints.length; i++) {
                for (let j = i + 1; j < allPoints.length; j++) {
                    const p1 = allPoints[i];
                    const p2 = allPoints[j];

                    // --- KEY FIX FOR JITTER & KNOTS ---
                    // If points belong to the same rope and are adjacent (neighbors),
                    // SKIP collision checks. The Stick constraint handles their distance.
                    // This prevents the Stick (pulling in) and Collision (pushing out) from fighting.
                    if (p1.ropeId === p2.ropeId && Math.abs(i - j) === 1) {
                        continue;
                    }
                    
                    const dx = p1.x - p2.x;
                    const dy = p1.y - p2.y;
                    const distSq = dx*dx + dy*dy;
                    
                    // Collision Radius / Repulsion Zone
                    // For non-neighbors, we want a larger buffer to prevent knotting.
                    // We set it to slightly larger than the visual thickness to keep ropes
                    // looking volumous but not floating too far apart.
                    const touchDist = p1.radius + p2.radius;
                    
                    // 1.5 multiplier creates a "force field" slightly larger than the rope itself.
                    // Since neighbors are ignored, this prevents non-neighbors from getting too close,
                    // effectively preventing sharp folds and knots.
                    const minDist = touchDist * 1.5; 
                    
                    if (distSq < minDist * minDist && distSq > 0) {
                        const dist = Math.sqrt(distSq);
                        const overlap = minDist - dist;
                        // Push apart
                        const nx = dx / dist;
                        const ny = dy / dist;
                        
                        // Weight by locked state (locked points have infinite mass essentially)
                        if (p1.isLocked && !p2.isLocked) {
                             p2.x -= nx * overlap;
                             p2.y -= ny * overlap;
                        } else if (!p1.isLocked && p2.isLocked) {
                             p1.x += nx * overlap;
                             p1.y += ny * overlap;
                        } else if (!p1.isLocked && !p2.isLocked) {
                             p1.x += nx * overlap * 0.5;
                             p1.y += ny * overlap * 0.5;
                             p2.x -= nx * overlap * 0.5;
                             p2.y -= ny * overlap * 0.5;
                        }
                    }
                }
            }
        }
    };

    const isFist = (landmarks: any[]) => {
        // Simple heuristic: distance from fingertips to wrist (0)
        // Landmarks: 0=wrist, 8=index_tip, 12=middle_tip, 16=ring_tip, 20=pinky_tip
        // If tips are close to wrist or palm center (9), it's a fist.
        
        const wrist = landmarks[0];
        const tips = [8, 12, 16, 20];
        let totalDist = 0;
        
        // Use index 9 (Middle Finger MCP - roughly palm center) for better stability
        const palmCenter = landmarks[9];

        for (const tipIdx of tips) {
            const tip = landmarks[tipIdx];
            const d = Math.hypot(tip.x - palmCenter.x, tip.y - palmCenter.y);
            totalDist += d;
        }
        
        // Threshold depends on normalized coordinates, usually < 0.15 is tight fist
        const avgDist = totalDist / tips.length;
        return avgDist < 0.12; 
    };


    const sketch = (p: p5) => {
      p.setup = () => {
        const canvas = p.createCanvas(canvasWidth, canvasHeight);
        canvas.parent(containerRef.current!);
        
        video = p.createCapture(p.VIDEO);
        video.size(CONFIG.segWidth, CONFIG.segHeight);
        video.hide();
        
        p.frameRate(60);
        
        // Note: Ropes are now spawned sequentially in draw()
      };

      p.windowResized = () => {
        canvasWidth = window.innerWidth;
        canvasHeight = window.innerHeight;
        p.resizeCanvas(canvasWidth, canvasHeight);
      };

      const spawnRope = () => {
          if (ropes.length >= CONFIG.ropeCount) return;
          
          const r = p.random(100, 255);
          const g = p.random(100, 200);
          const b = p.random(200, 255);
          
          const startX = p.random(100, p.width - 100);
          const startY = p.height + 150; // Start well below screen
          
          // Unique ID for each rope
          const ropeId = ropes.length;

          const rope = new Rope(
              p, 
              startX, 
              startY, 
              CONFIG.ropeSegments, 
              20, // segment length
              CONFIG.ropeThickness, 
              p.color(r, g, b, 200),
              ropeId
          );
          ropes.push(rope);
          allPoints.push(...rope.points);
      };

      const drawGradient = () => {
        const c1 = p.color(15, 23, 42); 
        const c2 = p.color(49, 46, 129);
        p.noFill();
        for (let y = 0; y <= p.height; y++) {
          const inter = p.map(y, 0, p.height, 0, 1);
          const c = p.lerpColor(c1, c2, inter);
          p.stroke(c);
          p.line(0, y, p.width, y);
        }
      };

      // Existing body contour logic
      const processAndDrawContour = () => {
        if (!segmentationResult?.confidenceMasks) return;
        
        const mask = segmentationResult.confidenceMasks[0];
        const float32Data = mask.getAsFloat32Array();
        const { width, height } = mask;

        const scaleX = p.width / width;
        const scaleY = p.height / height;

        p.stroke(CONFIG.strokeColor[0], CONFIG.strokeColor[1], CONFIG.strokeColor[2]);
        p.strokeWeight(CONFIG.strokeWeight);
        p.noFill();
        p.strokeCap(p.ROUND);
        p.strokeJoin(p.ROUND);

        p.beginShape(p.LINES);
        for (let y = 0; y < height; y += CONFIG.scanStride) {
          for (let x = 0; x < width; x += CONFIG.scanStride) {
            const index = y * width + x;
            const val = float32Data[index];

            if (val > 0.5) {
              if (x + 1 < width && float32Data[index + 1] <= 0.5) {
                   const sx = (width - x) * scaleX; // Mirroring
                   const sy = y * scaleY;
                   p.vertex(sx, sy);
                   p.vertex(sx, sy + scaleY);
              }
               if (x - 1 >= 0 && float32Data[index - 1] <= 0.5) {
                   const sx = (width - x) * scaleX;
                   const sy = y * scaleY;
                   p.vertex(sx, sy);
                   p.vertex(sx, sy + scaleY);
              }
              if (y + 1 < height && float32Data[(y + 1) * width + x] <= 0.5) {
                    const sx = (width - x) * scaleX;
                    const sy = y * scaleY;
                    p.vertex(sx, sy);
                    p.vertex(sx + scaleX, sy);
              }
               if (y - 1 >= 0 && float32Data[(y - 1) * width + x] <= 0.5) {
                    const sx = (width - x) * scaleX;
                    const sy = y * scaleY;
                    p.vertex(sx, sy);
                    p.vertex(sx + scaleX, sy);
              }
            }
          }
        }
        p.endShape();
      };

      const handlePhysicsInteraction = () => {
          // Reset locks
          let activeGrabPoints = new Set<VerletPoint>();

          if (handLandmarkerResult && handLandmarkerResult.landmarks) {
              for (const landmarks of handLandmarkerResult.landmarks) {
                  if (isFist(landmarks)) {
                      // Get hand position (Use Index Finger MCP or Palm Center)
                      // Index 9 is Middle Finger MCP
                      const handXNorm = 1 - landmarks[9].x; // Mirroring
                      const handYNorm = landmarks[9].y;
                      
                      const handX = handXNorm * p.width;
                      const handY = handYNorm * p.height;
                      
                      // Find closest point
                      let closestPoint: VerletPoint | null = null;
                      let minD = 100; // Interaction radius

                      for (const pt of allPoints) {
                          const d = p.dist(handX, handY, pt.x, pt.y);
                          if (d < minD) {
                              minD = d;
                              closestPoint = pt;
                          }
                      }

                      if (closestPoint) {
                          closestPoint.isLocked = true;
                          closestPoint.setPosition(handX, handY);
                          activeGrabPoints.add(closestPoint);
                          
                          // Visual indicator for grabbing
                          p.noStroke();
                          p.fill(255, 255, 255, 150);
                          p.circle(handX, handY, 30);
                      }
                  }
              }
          }

          // Release points that are not currently grabbed
          for (const pt of allPoints) {
              if (pt.isLocked && !activeGrabPoints.has(pt)) {
                  pt.isLocked = false;
              }
          }

          // Spawn new ropes over time
          if (p.frameCount % 45 === 0) {
              spawnRope();
          }

          // Physics Step
          resolveCollisions();
          ropes.forEach(rope => rope.update(p.width, p.height, CONFIG.gravity, CONFIG.friction));
          ropes.forEach(rope => rope.draw(p));
      };

      p.draw = () => {
        drawGradient();

        if (video && video.elt) {
            const videoElement = video.elt as HTMLVideoElement;
            if (videoElement.readyState >= 2) {
                const currentTime = videoElement.currentTime;
                if (currentTime !== lastVideoTime) {
                    lastVideoTime = currentTime;
                    const startTimeMs = performance.now();
                    
                    if (imageSegmenter) {
                        imageSegmenter.segmentForVideo(videoElement, startTimeMs, (result) => {
                            segmentationResult = result;
                        });
                    }
                    
                    if (handLandmarker) {
                        handLandmarkerResult = handLandmarker.detectForVideo(videoElement, startTimeMs);
                    }
                }
            }
        }

        handlePhysicsInteraction();
        processAndDrawContour();
      };
    };

    setupAI().then(() => {
        myP5 = new p5(sketch);
    });

    return () => {
      if (myP5) myP5.remove();
      if (imageSegmenter) imageSegmenter.close();
      if (handLandmarker) handLandmarker.close();
    };
  }, []);

  return (
    <div ref={containerRef} className="w-full h-full">
      {!isLoaded && !error && (
        <div className="absolute inset-0 flex items-center justify-center text-cyan-400 z-50">
          <div className="flex flex-col items-center gap-4">
             <div className="w-8 h-8 border-4 border-cyan-400 border-t-transparent rounded-full animate-spin"></div>
             <p className="font-mono text-sm tracking-widest animate-pulse">INITIALIZING PHYSICS & AI...</p>
          </div>
        </div>
      )}
      {error && (
        <div className="absolute inset-0 flex items-center justify-center text-red-500 z-50">
          <p className="font-mono bg-black/80 p-4 border border-red-500 rounded">{error}</p>
        </div>
      )}
    </div>
  );
};

export default BodyOutlineSketch;