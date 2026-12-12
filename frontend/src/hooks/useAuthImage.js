import { useEffect, useState } from "react";
import { analysisApi } from "../services/api";

/** Images are private, so they are fetched with the auth header and shown from a blob URL. */
export function useAuthImage(id, kind) {
  const [url, setUrl] = useState(null);
  useEffect(() => {
    let alive = true, made = null;
    setUrl(null);
    if (id) analysisApi.file(id, kind).then((u) => { made = u; alive ? setUrl(u) : URL.revokeObjectURL(u); }).catch(() => {});
    return () => { alive = false; if (made) URL.revokeObjectURL(made); };
  }, [id, kind]);
  return url;
}
