import { createContext, useContext, useEffect, useState, useCallback } from "react";
import { authApi, getToken, setToken, setUnauthorizedHandler } from "../services/api";

const Ctx = createContext(null);
export const useAuth = () => useContext(Ctx);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(!!getToken());

  const logout = useCallback(() => { setToken(null); setUser(null); }, []);
  useEffect(() => {
    setUnauthorizedHandler(logout);
    if (getToken()) authApi.me().then(setUser).catch(logout).finally(() => setLoading(false));
  }, [logout]);

  const accept = (res) => { setToken(res.access_token); setUser(res.user); };
  const login = async (email, password) => accept(await authApi.login({ email, password }));
  const register = async (name, email, password) => accept(await authApi.register({ name, email, password }));

  return <Ctx.Provider value={{ user, loading, login, register, logout }}>{children}</Ctx.Provider>;
}
