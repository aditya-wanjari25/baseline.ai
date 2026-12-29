import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Hand as HandIcon } from 'lucide-react'
import { answerHand, type Hand } from '../api'
import { Card } from './ui'
import { btn } from './styles'

/** Shown only when the racket hand couldn't be detected from the video. */
export function HandQuestion({ jobId }: { jobId: string }) {
  const queryClient = useQueryClient()
  const answer = useMutation({
    mutationFn: (hand: Hand) => answerHand(jobId, hand),
    // The job comes back as pending, which swaps this for the progress view
    // and starts polling again.
    onSuccess: (job) => queryClient.setQueryData(['job', jobId], job),
    // Most likely answered in another tab; show wherever the job really is.
    onError: () => queryClient.invalidateQueries({ queryKey: ['job', jobId] }),
  })

  return (
    <div className="mx-auto max-w-xl animate-rise">
      <Card className="p-6 text-center sm:p-10">
        <span className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-accent-soft text-accent">
          <HandIcon className="h-6 w-6" />
        </span>
        <h1 className="mt-5 text-2xl font-bold tracking-tight text-fg">Which hand do you play with?</h1>
        <p className="mt-3 text-[15px] leading-relaxed text-fg-muted">
          We couldn’t tell from this clip. Pick one and we’ll carry on with the analysis.
        </p>
        <div className="mt-7 flex justify-center gap-3">
          {(['left', 'right'] as const).map((hand) => (
            <button
              key={hand}
              type="button"
              disabled={answer.isPending}
              onClick={() => answer.mutate(hand)}
              className={`${btn.secondary} ${btn.md} min-w-32`}
            >
              {hand === 'left' ? 'Left hand' : 'Right hand'}
            </button>
          ))}
        </div>
        {answer.isError && (
          <p role="alert" className="mt-4 text-sm text-danger">
            {answer.error.message}
          </p>
        )}
      </Card>
    </div>
  )
}
