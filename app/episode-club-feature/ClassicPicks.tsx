"use client";

import Link from "next/link";
import { useState, useTransition } from "react";
import { addShowToClub } from "@/lib/actions/shows";
import type { ClassicPicksPayload, ClassicPickWithPoster } from "@/app/api/clubs/[clubId]/classic-picks/route";
import { Avatar } from "./Avatar";
import { FormError } from "./FormError";
import { Icon } from "./Icon";
import { Poster } from "./Poster";

type Member = { id: string; name: string; avatar: string | null };

/**
 * "From the vault": classic-TV picks from ClubRec, the PyTorch recommender from the ECE 386 project.
 * Picks maximize the club's average predicted enjoyment; every member's predicted rating is shown next to each pick.
 * AI attribution: written with Claude Code (Claude Opus 5.5); see ATTRIBUTION.md in lillytpress/episode-club-ml.
 */
export function ClassicPicks({ clubId, members, onBill }: { clubId: string; members: Member[]; onBill: number[] }) {
  const [data, setData] = useState<ClassicPicksPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const byId = new Map(members.map((m) => [m.id, m]));

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`/api/clubs/${clubId}/classic-picks`);
      const body = await res.json().catch(() => null);
      if (!res.ok || !body?.picks) setError(body?.error ?? "Couldn't dig up picks right now. Try again in a bit.");
      else setData(body);
    } catch {
      setError("You seem to be offline. Check your connection and try again.");
    } finally {
      setLoading(false);
    }
  }

  const totalMatched = data ? Object.values(data.matched).reduce((a, b) => a + b, 0) : 0;

  return (
    <div className="card">
      {!data ? (
        <div className="text-center">
          <Icon name="film" className="mx-auto size-10 text-amber" />
          <p className="mt-3 text-muted">
            Our own recommender, trained on 938,000 real TV ratings, finds classic shows (pre-2006) your whole club
            is likely to enjoy.
          </p>
          <button type="button" onClick={load} disabled={loading} className="btn btn-soft mt-4 min-h-11 px-5">
            {loading ? "Digging through the vault…" : "Dig up classic picks"}
          </button>
        </div>
      ) : (
        <>
          <p className="text-sm text-muted">
            {totalMatched > 0
              ? `Based on ${totalMatched} of your club's ratings of shows our model knows.`
              : "None of your club's shows are in the model's catalog yet, so these are crowd favorites. Rate a classic to personalize them."}
          </p>
          <ul className="mt-5 space-y-5">
            {data.picks.map((p) => (
              <PickCard key={p.name} pick={p} clubId={clubId} onBill={onBill} byId={byId} />
            ))}
          </ul>
          <p className="mt-6 text-xs text-muted">
            ClubRec · two-head PyTorch model trained on Netflix Prize TV ratings (1998–2005) · picks ranked by the club&apos;s average predicted score
          </p>
        </>
      )}
      {error && (
        <div className="mt-3">
          <FormError message={error} />
        </div>
      )}
    </div>
  );
}

function PickCard({
  pick,
  clubId,
  onBill,
  byId,
}: {
  pick: ClassicPickWithPoster;
  clubId: string;
  onBill: number[];
  byId: Map<string, Member>;
}) {
  const [pending, startTransition] = useTransition();
  const [added, setAdded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inClub = added || (pick.tmdb_id !== null && onBill.includes(pick.tmdb_id));

  function add() {
    if (pick.tmdb_id === null) return;
    const tmdbId = pick.tmdb_id;
    setError(null);
    startTransition(async () => {
      const res = await addShowToClub(clubId, tmdbId);
      if (res.ok) setAdded(true);
      else setError(res.error);
    });
  }

  return (
    <li className="flex gap-4">
      <div className="w-20 shrink-0">
        <Poster path={pick.poster_path} title={pick.name} size="w185" />
      </div>
      <div className="min-w-0 flex-1">
        <p className="font-semibold leading-snug">{pick.name}</p>
        <ul className="mt-2 flex flex-wrap gap-x-3 gap-y-1.5" aria-label="Predicted ratings">
          {Object.entries(pick.stars).map(([id, stars]) => {
            const m = byId.get(id);
            if (!m) return null;
            return (
              <li key={id} className="flex items-center gap-1.5 text-sm">
                <Avatar value={m.avatar} className="size-6" />
                <span className="sr-only">{m.name}:</span>
                <Icon name="star" className="size-3.5 text-amber" />
                <span className="tabular-nums">{stars.toFixed(1)}</span>
              </li>
            );
          })}
        </ul>
        <div className="mt-2.5">
          {pick.tmdb_id === null ? (
            <p className="text-xs text-muted">Couldn&apos;t find this one on TMDB.</p>
          ) : inClub ? (
            <Link href={`/shows/${pick.tmdb_id}?club=${clubId}`} className="inline-flex items-center gap-1.5 text-sm font-semibold text-reel">
              <Icon name="check" className="size-4" /> On the bill
            </Link>
          ) : (
            <button type="button" onClick={add} disabled={pending} className="btn btn-soft min-h-10 px-4 text-sm">
              <Icon name="plus" className="size-4" /> {pending ? "Adding…" : "Add to club"}
            </button>
          )}
        </div>
        {error && (
          <div className="mt-2">
            <FormError message={error} />
          </div>
        )}
      </div>
    </li>
  );
}
