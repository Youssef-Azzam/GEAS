import React, { useState, useEffect } from 'react';

/**
 * Toast Notification Component
 * Provides temporary UI feedback for user actions
 */
const Toast = ({ message, type = 'info', duration = 3000, onClose }) => {
  const [isVisible, setIsVisible] = useState(true);

  useEffect(() => {
    const timer = setTimeout(() => {
      setIsVisible(false);
      setTimeout(onClose, 300); // Wait for fade out animation
    }, duration);

    return () => clearTimeout(timer);
  }, [duration, onClose]);

  const typeStyles = {
    success: 'bg-secondary-container text-secondary border-secondary',
    error: 'bg-error-container text-error border-error',
    warning: 'bg-tertiary-container text-tertiary border-tertiary',
    info: 'bg-primary-container text-primary border-primary',
  };

  const icons = {
    success: 'check_circle',
    error: 'error',
    warning: 'warning',
    info: 'info',
  };

  return (
    <div
      className={`fixed bottom-6 right-6 z-[9999] ${typeStyles[type]} border-2 rounded-lg px-5 py-4 shadow-2xl flex items-center gap-3 min-w-[300px] transition-all duration-300 ${
        isVisible ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-4'
      }`}
    >
      <span className="material-symbols-outlined text-2xl">{icons[type]}</span>
      <div className="flex-1">
        <p className="font-semibold text-sm">{message}</p>
      </div>
      <button
        onClick={() => {
          setIsVisible(false);
          setTimeout(onClose, 300);
        }}
        className="hover:opacity-70 transition-opacity"
      >
        <span className="material-symbols-outlined text-lg">close</span>
      </button>
    </div>
  );
};

/**
 * ToastContainer - Manages multiple toasts
 */
export const ToastContainer = () => {
  const [toasts, setToasts] = useState([]);

  // Expose addToast globally
  useEffect(() => {
    window.addToast = (message, type = 'info', duration = 3000) => {
      const id = Date.now();
      setToasts((prev) => [...prev, { id, message, type, duration }]);
    };

    return () => {
      delete window.addToast;
    };
  }, []);

  const removeToast = (id) => {
    setToasts((prev) => prev.filter((toast) => toast.id !== id));
  };

  return (
    <>
      {toasts.map((toast) => (
        <Toast
          key={toast.id}
          message={toast.message}
          type={toast.type}
          duration={toast.duration}
          onClose={() => removeToast(toast.id)}
        />
      ))}
    </>
  );
};

export default Toast;
