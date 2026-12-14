import React, { createContext, useContext, useEffect, useState } from 'react';
import { authApi } from '../api/client';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => {
    try {
      const raw = localStorage.getItem('automlops_user');
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const token = localStorage.getItem('automlops_token');
    if (!token) {
      setLoading(false);
      return;
    }
    authApi
      .me()
      .then((u) => {
        setUser(u);
        localStorage.setItem('automlops_user', JSON.stringify(u));
      })
      .catch(() => {
        localStorage.removeItem('automlops_token');
        localStorage.removeItem('automlops_user');
        setUser(null);
      })
      .finally(() => setLoading(false));
  }, []);

  const loginSuccess = (tokenRes) => {
    localStorage.setItem('automlops_token', tokenRes.access_token);
    localStorage.setItem('automlops_user', JSON.stringify(tokenRes.user));
    setUser(tokenRes.user);
  };

  const logout = async () => {
    try {
      await authApi.logout();
    } catch {
      // ignore network failure on logout
    }
    localStorage.removeItem('automlops_token');
    localStorage.removeItem('automlops_user');
    setUser(null);
  };

  return (
    <AuthContext.Provider value={{ user, loading, loginSuccess, logout, setUser }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);
