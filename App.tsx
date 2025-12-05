import React from 'react';
import BodyOutlineSketch from './components/BodyOutlineSketch';

const App: React.FC = () => {
  return (
    <div className="relative w-full h-screen flex items-center justify-center bg-black overflow-hidden">
      <div className="absolute top-4 left-4 z-10 pointer-events-none">
        <h1 className="text-white text-2xl font-bold tracking-wider opacity-80">BODY CONTOUR</h1>
        <p className="text-cyan-400 text-sm font-mono mt-1 opacity-70">Detecting human presence...</p>
      </div>
      
      <BodyOutlineSketch />
      
      <div className="absolute bottom-4 right-4 z-10 pointer-events-none text-right">
         <p className="text-white/30 text-xs font-mono">POWERED BY MEDIAPIPE & P5.JS</p>
      </div>
    </div>
  );
};

export default App;