// likeness's data files (face model, hand models, MediaPipe worker) are copied to public/likeness by
// scripts/copy-assets.mjs; point likeness there, relative to the page so builds work from any folder.
import { setAssetBase } from "likeness";

setAssetBase(new URL(`${import.meta.env.BASE_URL}likeness/`, document.baseURI).href);
