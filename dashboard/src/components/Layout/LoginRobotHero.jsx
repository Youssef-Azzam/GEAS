import React from 'react';
import { InteractiveRobotSpline } from '@/components/ui/interactive-3d-robot';

const ROBOT_SCENE_URL = import.meta.env.VITE_LOGIN_ROBOT_SCENE_URL
  || 'https://prod.spline.design/PyzDhpQ9E5f1E3MT/scene.splinecode';

export default function LoginRobotHero() {
  return (
    <aside className="login-robot-hero" aria-label="Interactive grid advisory hero">
      <div className="login-robot-shell">
        <InteractiveRobotSpline
          scene={ROBOT_SCENE_URL}
          className="login-robot-frame"
        />
      </div>
      <div className="login-robot-caption">
        <div className="login-robot-kicker">Advisory Digital Twin</div>
        <h2>Secure grid operations cockpit</h2>
        <p>
          Authenticate to open the role-based dashboard for grid operators, EV operators, and admin evidence review.
        </p>
      </div>
    </aside>
  );
}
