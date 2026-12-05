import {sessionTitle} from '../lib/session-title';
import { tr } from '../lib/i18n';
import { useRef, useState } from 'react';
import { ArtifactTabs, type ExtraPreviewTab } from './ArtifactPanel';
import { FloatingMenu } from './FloatingMenu';
import { Icon, IconBtn } from './ui';
import { SamplingDrawer } from '../app/SamplingDrawer';
import { downloadSessionLog } from '../lib/session-log';
import { ChatModelPicker } from './ChatModelPicker';
import { HeaderContextMeter } from './TelemetryPopover';
import { allCodePreviews } from '../lib/code-preview';
import { previewVersion } from '../lib/preview-merge';
import type { Session } from '../lib/types';
import type { PreviewArtifact } from '../lib/artifacts';
export function ChatToolbar({ session, items, selected, onSelect, onClose, onCloseTab, inline, expanded, onExpand, extraTabs = [], previewWidth }: {
    previewWidth?: number;
    extraTabs?: ExtraPreviewTab[];
    session: Session | null;
    items: PreviewArtifact[];
    selected: string | null;
    onSelect: (id: string) => void;
    onClose: () => void;
    onCloseTab: (id: string) => void;
    inline: boolean;
    expanded: boolean;
    onExpand: () => void;
}) {
    const [menu, setMenu] = useState(false), [settings, setSettings] = useState(false);
    const menuRef = useRef<HTMLButtonElement>(null);
    const previews = !!selected && inline;
    const [, setSeenRev] = useState(0);
    const seenRef = useRef<{ sessionKey: string; seen: Set<string> }>({ sessionKey: '', seen: new Set() });
    const sessionKey = session?.id ?? '__new__';
    if (seenRef.current.sessionKey !== sessionKey) {
        const initial = new Set<string>();
        for (const msg of session?.messages ?? []) {
            for (const a of msg.artifacts ?? []) initial.add(`${a.id}:${previewVersion(a)}`);
            if (msg.role === 'assistant' && !msg.streaming && msg.content) {
                for (const a of allCodePreviews(msg.id, msg.content)) initial.add(`${a.id}:${previewVersion(a)}`);
            }
        }
        for (const t of extraTabs) initial.add(`${t.id}:extra`);
        seenRef.current = { sessionKey, seen: initial };
    }
    const tabSigs = [
        ...items.map(a => ({ id: a.id, sig: `${a.id}:${previewVersion(a)}` })),
        ...extraTabs.map(t => ({ id: t.id, sig: `${t.id}:extra` })),
    ];
    if (selected) {
        for (const t of tabSigs) {
            if (t.id === selected) seenRef.current.seen.add(t.sig);
        }
    }
    const unseenTab = !selected ? [...tabSigs].reverse().find(t => !seenRef.current.seen.has(t.sig)) : undefined;
    const unseenPreview = !!unseenTab;
    const title = session ? sessionTitle(session) : tr('New chat');
    return <header className="chat-toolbar" style={previews && !expanded && previewWidth ? { gridTemplateColumns: `minmax(0,1fr) ${previewWidth}px` } : undefined} data-timeskip={selected?.startsWith('time-skip:') || undefined} data-preview={previews || undefined} data-expanded={expanded && previews || undefined}>
    <div className="chat-toolbar__conversation"><h1 title={title}>{title}</h1><ChatModelPicker /><span className="spacer"/><HeaderContextMeter session={session}/><button ref={menuRef} className="st-btn st-btn--icon" title={tr("Chat options")} aria-label={tr("Chat options")} aria-haspopup="menu" aria-expanded={menu} onClick={() => setMenu(v => !v)}><Icon name="ellipsis"/></button>{tr(!selected && (items.length || extraTabs.length) ? <button type="button" className="st-btn st-btn--icon chat-preview-toggle" data-unseen={unseenPreview || undefined} title={tr("Open previews")} aria-label={tr("Open previews")} onClick={() => { for (const t of tabSigs) seenRef.current.seen.add(t.sig); setSeenRev(v => v + 1); onSelect(unseenTab?.id ?? extraTabs.at(-1)?.id ?? items.at(-1)?.id ?? items[0].id); }}><Icon name="panel" size={18}/>{unseenPreview ? <i className="chat-preview-toggle__dot" aria-hidden="true"/> : null}</button> : null)}</div>
    {tr(previews ? <div className="chat-toolbar__previews"><ArtifactTabs extraTabs={extraTabs} onCloseTab={onCloseTab} items={items} selected={selected} onSelect={onSelect}/><div className="preview-window-actions"><div id="preview-file-actions" className="preview-file-actions"/><IconBtn name={expanded ? 'contract' : 'expand'} title={tr(expanded ? 'Exit full screen preview' : 'Full screen preview')} onClick={onExpand}/><IconBtn name="panel" title={tr("Collapse preview sidebar")} onClick={onClose}/></div></div> : null)}
    {tr(menu ? <FloatingMenu anchor={menuRef.current} title={tr("Chat options")} onClose={() => setMenu(false)}><button role="menuitem" className="menu__item" onClick={() => { setMenu(false); setSettings(true); }}><Icon name="sliders"/>{tr("Response settings")}</button><button role="menuitem" className="menu__item" disabled={!session} onClick={() => { if (session)
        downloadSessionLog(session); setMenu(false); }}><Icon name="download"/>{tr("Download session log")}</button></FloatingMenu> : null)}
    <SamplingDrawer open={settings} onClose={() => setSettings(false)}/>
  </header>;
}
