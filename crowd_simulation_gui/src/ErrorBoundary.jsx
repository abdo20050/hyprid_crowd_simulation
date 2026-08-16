import React from 'react';

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error("ErrorBoundary caught an error", error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{
          padding: '24px',
          margin: '40px auto',
          maxWidth: '600px',
          background: '#1e293b',
          border: '1px solid #ef4444',
          borderRadius: '8px',
          color: '#f8fafc',
          fontFamily: 'system-ui, sans-serif',
          textAlign: 'center'
        }}>
          <h2 style={{ color: '#f87171', marginBottom: '12px' }}>⚠️ Something went wrong</h2>
          <p style={{ color: '#cbd5e1', fontSize: '14px', marginBottom: '20px' }}>
            The application crashed due to a rendering error. Please try reloading the page.
          </p>
          <pre style={{
            background: '#0f172a',
            padding: '12px',
            borderRadius: '4px',
            fontSize: '12px',
            color: '#f43f5e',
            overflowX: 'auto',
            textAlign: 'left',
            marginBottom: '20px'
          }}>
            {this.state.error?.toString()}
          </pre>
          <button 
            onClick={() => window.location.reload()}
            style={{
              background: '#3b82f6',
              color: 'white',
              border: 'none',
              padding: '10px 20px',
              borderRadius: '4px',
              cursor: 'pointer',
              fontWeight: '600'
            }}
          >
            Reload Page
          </button>
        </div>
      );
    }

    return this.props.children;
  }
}

export default ErrorBoundary;
